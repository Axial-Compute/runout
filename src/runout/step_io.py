"""Optional lazy STEP B-Rep surface-mesh adapter supporting both ``nanocct`` and ``OCP``.

Neither ``nanocct`` nor ``OCP`` is imported at module import time; the first installed
OpenCASCADE Python binding is loaded lazily only when a STEP file or byte buffer is read.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import importlib
import importlib.util
import math
import multiprocessing
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

__all__ = [
    "step_backend_available",
    "extract_step_surface_mesh",
    "extract_step_surface_mesh_with_faces",
    "extract_step_surface_mesh_from_source",
]

_OCCT_REQUIRED_SUBMODULES: tuple[str, ...] = (
    "STEPControl",
    "IFSelect",
    "BRepMesh",
    "BRepTools",
    "BRep",
    "TopExp",
    "TopAbs",
    "TopLoc",
    "TopoDS",
    "GProp",
    "BRepGProp",
    "BRepCheck",
    "Bnd",
    "BRepBndLib",
)

_CACHED_OCCT: tuple[str, SimpleNamespace] | None = None


def step_backend_available() -> str | None:
    """Return ``'nanocct'`` or ``'OCP'`` if an OpenCASCADE STEP backend is importable, else ``None``."""
    if _CACHED_OCCT is not None:
        return _CACHED_OCCT[0]
    for pkg in ("nanocct", "OCP"):
        if importlib.util.find_spec(pkg) is None:
            continue
        try:
            if importlib.util.find_spec(f"{pkg}.STEPControl") is not None:
                return pkg
        except ModuleNotFoundError:
            continue
    return None


def _load_occt() -> tuple[str, SimpleNamespace]:
    """Lazily import either ``nanocct`` or ``OCP`` and cache the namespace."""
    global _CACHED_OCCT
    if _CACHED_OCCT is not None:
        return _CACHED_OCCT

    last_err: Exception | None = None
    for pkg in ("nanocct", "OCP"):
        try:
            mods: dict[str, Any] = {}
            for sub in _OCCT_REQUIRED_SUBMODULES:
                mods[sub] = importlib.import_module(f"{pkg}.{sub}")
            try:
                mods["Message"] = importlib.import_module(f"{pkg}.Message")
            except Exception:
                mods["Message"] = None
            _CACHED_OCCT = (pkg, SimpleNamespace(**mods))
            return _CACHED_OCCT
        except Exception as exc:
            last_err = exc

    raise ImportError(
        "STEP import requires either `nanocct` or `OCP` (`cadquery-ocp`). "
        'Install with `pip install "runout[step]"` (Python 3.12) or `pip install cadquery-ocp`.'
    ) from last_err


def _occt_static(cls: Any, name: str) -> Any:
    fn = getattr(cls, f"{name}_s", None)
    if fn is not None:
        return fn
    fn = getattr(cls, name, None)
    if fn is not None:
        return fn
    raise AttributeError(f"OpenCASCADE type {cls!r} exposes neither {name}_s nor {name}")


def _occt_to_face(oc: SimpleNamespace) -> Any:
    fn = getattr(oc.TopoDS, "Face", None)
    if callable(fn):
        return fn
    topods_cls = getattr(oc.TopoDS, "TopoDS", None)
    if topods_cls is not None:
        return _occt_static(topods_cls, "Face")
    raise AttributeError("Unable to locate TopoDS.Face / TopoDS.Face_s cast helper")


@contextlib.contextmanager
def _quiet_occt_messenger(oc: SimpleNamespace) -> Iterator[None]:
    """Suppress verbose OpenCASCADE console messages during STEP read/meshing."""
    msg_mod = getattr(oc, "Message", None)
    if msg_mod is None:
        yield
        return
    messenger = None
    saved_printers: list[Any] = []
    try:
        msg_cls = getattr(msg_mod, "Message", None)
        if msg_cls is not None:
            get_default = _occt_static(msg_cls, "DefaultMessenger")
            messenger = get_default()
            printers = messenger.Printers()
            for i in range(1, int(printers.Length()) + 1):
                saved_printers.append(printers.Value(i))
            if saved_printers:
                messenger.RemovePrinters(saved_printers[0].DynamicType())
    except Exception:
        messenger = None
        saved_printers = []
    try:
        yield
    finally:
        if messenger is not None and saved_printers:
            for p in saved_printers:
                try:
                    messenger.AddPrinter(p)
                except Exception:
                    pass


def _shape_aabb(shape: Any, oc: SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    box = oc.Bnd.Bnd_Box()
    add_fn = _occt_static(oc.BRepBndLib.BRepBndLib, "Add")
    add_fn(shape, box)
    if box.IsVoid():
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if hasattr(box, "CornerMin") and hasattr(box, "CornerMax"):
        cmin = box.CornerMin()
        cmax = box.CornerMax()
        lo = np.array([float(cmin.X()), float(cmin.Y()), float(cmin.Z())], dtype=np.float64)
        hi = np.array([float(cmax.X()), float(cmax.Y()), float(cmax.Z())], dtype=np.float64)
        return lo, hi
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (
        np.array([float(xmin), float(ymin), float(zmin)], dtype=np.float64),
        np.array([float(xmax), float(ymax), float(zmax)], dtype=np.float64),
    )


def _count_solids(shape: Any, oc: SimpleNamespace) -> int:
    exp = oc.TopExp.TopExp_Explorer(shape, oc.TopAbs.TopAbs_SOLID)
    n = 0
    while exp.More():
        n += 1
        exp.Next()
    return n


def _weld_and_orient_surface_mesh(
    raw_verts: np.ndarray,
    raw_tris: np.ndarray,
    *,
    raw_face_ids: np.ndarray | None = None,
    weld_tol_mm: float = 1.0e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float, int, int]:
    """Weld coincident B-Rep seam vertices in FP64, drop degenerates, and orient outward.

    Returns ``(verts_mm, tris, face_ids, signed_vol_mm3, n_open_edges, n_nonmanifold_edges)``.
    """
    verts_in = np.asarray(raw_verts, dtype=np.float64).reshape(-1, 3)
    tris_in = np.asarray(raw_tris, dtype=np.int32).reshape(-1, 3)
    fids_in = None if raw_face_ids is None else np.asarray(raw_face_ids, dtype=np.int32).reshape(-1)

    if verts_in.shape[0] == 0 or tris_in.shape[0] == 0:
        empty_fids = None if fids_in is None else np.zeros(0, dtype=np.int32)
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
            empty_fids,
            0.0,
            0,
            0,
        )

    if weld_tol_mm > 0.0:
        from .mesh_utils import _weld_points_tol_fp64

        verts, inv = _weld_points_tol_fp64(verts_in, float(weld_tol_mm))
        tris = np.ascontiguousarray(inv[tris_in], dtype=np.int32)
    else:
        verts = np.ascontiguousarray(verts_in, dtype=np.float64)
        tris = np.ascontiguousarray(tris_in, dtype=np.int32)

    # Drop degenerate triangles (repeated vertices or vanishing area)
    non_rep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    if np.any(non_rep):
        tris_nr = tris[non_rep]
        v0 = verts[tris_nr[:, 0]]
        v1 = verts[tris_nr[:, 1]]
        v2 = verts[tris_nr[:, 2]]
        area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        valid_area = area2 > 1.0e-24
        tris = np.ascontiguousarray(tris_nr[valid_area], dtype=np.int32)
        if fids_in is not None:
            fids: np.ndarray | None = np.ascontiguousarray(fids_in[non_rep][valid_area], dtype=np.int32)
        else:
            fids = None
    else:
        tris = np.zeros((0, 3), dtype=np.int32)
        fids = None if fids_in is None else np.zeros(0, dtype=np.int32)

    if tris.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), tris, fids, 0.0, 0, 0

    # Compact to only vertices referenced by surviving triangles
    used_v, remap_inv = np.unique(tris.ravel(), return_inverse=True)
    verts = np.ascontiguousarray(verts[used_v], dtype=np.float64)
    tris = np.ascontiguousarray(remap_inv.reshape(-1, 3), dtype=np.int32)

    # Undirected edge counts for watertight / manifold diagnostics
    eu = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]]).astype(np.int64)
    ev = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]]).astype(np.int64)
    elo = np.minimum(eu, ev)
    ehi = np.maximum(eu, ev)
    ekeys = (elo << 32) | ehi
    _, counts = np.unique(ekeys, return_counts=True)
    n_open = int(np.count_nonzero(counts == 1))
    n_nonmanifold = int(np.count_nonzero(counts > 2))

    # Centered FP64 signed volume; orient watertight shells outward
    c = verts.mean(axis=0)
    w0 = verts[tris[:, 0]] - c
    w1 = verts[tris[:, 1]] - c
    w2 = verts[tris[:, 2]] - c
    signed_vol = float(np.sum(np.einsum("ij,ij->i", w0, np.cross(w1, w2))) / 6.0)
    if n_open == 0 and signed_vol < 0.0:
        tris = np.ascontiguousarray(tris[:, [0, 2, 1]], dtype=np.int32)
        signed_vol = -signed_vol

    return verts, tris, fids, signed_vol, n_open, n_nonmanifold


def extract_step_surface_mesh_with_faces(
    step_path: str | Path,
    *,
    linear_deflection_mm: float | None = 0.05,
    angular_deflection_rad: float | None = 0.25,
    target_mesh_size_mm: float | None = None,
    check_brep: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Extract a welded, outward-oriented FP64 triangle mesh + per-triangle B-Rep face IDs.

    Returns ``(verts_mm, tris, tri_face_ids, exact_occt_volume_mm3, metadata)``.
    """
    t0 = time.perf_counter()
    path = Path(step_path)
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")

    if linear_deflection_mm is None:
        if (
            target_mesh_size_mm is not None
            and math.isfinite(float(target_mesh_size_mm))
            and float(target_mesh_size_mm) > 0.0
        ):
            lin_defl = min(0.12, max(0.04, 0.015 * float(target_mesh_size_mm)))
        else:
            lin_defl = 0.05
    else:
        lin_defl = float(linear_deflection_mm)

    ang_defl = 0.28 if angular_deflection_rad is None else float(angular_deflection_rad)
    if not (math.isfinite(lin_defl) and lin_defl > 0.0):
        raise ValueError(f"linear_deflection_mm must be finite and > 0, got {linear_deflection_mm!r}")
    if not (math.isfinite(ang_defl) and ang_defl > 0.0):
        raise ValueError(f"angular_deflection_rad must be finite and > 0, got {angular_deflection_rad!r}")

    backend_name, oc = _load_occt()

    with _quiet_occt_messenger(oc):
        reader = oc.STEPControl.STEPControl_Reader()
        status = reader.ReadFile(str(path))
        if status != oc.IFSelect.IFSelect_RetDone:
            raise RuntimeError(f"Failed to read STEP file {path} (IFSelect status={status})")
        reader.TransferRoots()
        shape = reader.OneShape()

    if shape is None or shape.IsNull():
        raise RuntimeError(f"STEP file contains no transferable B-Rep geometry: {path}")

    gprops = oc.GProp.GProp_GProps()
    vol_props_fn = _occt_static(oc.BRepGProp.BRepGProp, "VolumeProperties")
    vol_props_fn(shape, gprops)
    exact_vol_mm3 = float(gprops.Mass())
    if abs(exact_vol_mm3) > 1.0e-18:
        com = gprops.CentreOfMass()
        centroid_mm = (float(com.X()), float(com.Y()), float(com.Z()))
    else:
        centroid_mm = (0.0, 0.0, 0.0)

    lo_mm, hi_mm = _shape_aabb(shape, oc)
    if check_brep:
        try:
            analyzer = oc.BRepCheck.BRepCheck_Analyzer()
            if hasattr(analyzer, "SetParallel"):
                analyzer.SetParallel(True)
            analyzer.Init(shape)
            valid_brep = bool(analyzer.IsValid())
        except TypeError:
            valid_brep = bool(oc.BRepCheck.BRepCheck_Analyzer(shape).IsValid())
        n_solids = _count_solids(shape, oc)
    else:
        valid_brep = True
        n_solids = 1

    if linear_deflection_mm is None and target_mesh_size_mm is None:
        span_min = float(np.min(np.maximum(hi_mm - lo_mm, 1.0e-6)))
        lin_defl = min(0.15, max(0.05, 0.005 * span_min))

    clean_fn = _occt_static(oc.BRepTools.BRepTools, "Clean")
    with _quiet_occt_messenger(oc):
        clean_fn(shape)
        try:
            mesher = oc.BRepMesh.BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, True)
        except TypeError:
            mesher = oc.BRepMesh.BRepMesh_IncrementalMesh(shape, lin_defl, False, ang_defl, False)
        if not mesher.IsDone():
            raise RuntimeError(f"OCCT BRepMesh_IncrementalMesh failed on {path}")

    raw_verts_list: list[tuple[float, float, float]] = []
    raw_tris_list: list[tuple[int, int, int]] = []
    face_tri_counts: list[int] = []
    verts_extend = raw_verts_list.extend
    tris_extend = raw_tris_list.extend
    v_offset = 0
    face_idx = 0
    reversed_ori = oc.TopAbs.TopAbs_REVERSED
    triangulation_fn = _occt_static(oc.BRep.BRep_Tool, "Triangulation")
    to_face = _occt_to_face(oc)
    location_cls = oc.TopLoc.TopLoc_Location

    exp = oc.TopExp.TopExp_Explorer(shape, oc.TopAbs.TopAbs_FACE)
    while exp.More():
        face = to_face(exp.Current())
        loc = location_cls()
        tri = triangulation_fn(face, loc)
        if tri is not None and not (hasattr(tri, "IsNull") and tri.IsNull()):
            n_v = int(tri.NbNodes())
            n_t = int(tri.NbTriangles())
            if n_v > 0 and n_t > 0:
                get_node = tri.Node
                if loc.IsIdentity():
                    verts_extend(
                        [(p.X(), p.Y(), p.Z()) for p in map(get_node, range(1, n_v + 1))]
                    )
                else:
                    trsf = loc.Transformation()
                    mat = np.array(
                        [
                            [trsf.Value(1, 1), trsf.Value(1, 2), trsf.Value(1, 3)],
                            [trsf.Value(2, 1), trsf.Value(2, 2), trsf.Value(2, 3)],
                            [trsf.Value(3, 1), trsf.Value(3, 2), trsf.Value(3, 3)],
                        ],
                        dtype=np.float64,
                    )
                    trans = np.array(
                        [trsf.Value(1, 4), trsf.Value(2, 4), trsf.Value(3, 4)],
                        dtype=np.float64,
                    )
                    v_face = (
                        np.array(
                            [(p.X(), p.Y(), p.Z()) for p in map(get_node, range(1, n_v + 1))],
                            dtype=np.float64,
                        )
                        @ mat.T
                        + trans
                    )
                    verts_extend(v_face.tolist())
                get_tri = tri.Triangle
                off_m1 = v_offset - 1
                if face.Orientation() == reversed_ori:
                    tris_extend(
                        [
                            (t.Value(1) + off_m1, t.Value(3) + off_m1, t.Value(2) + off_m1)
                            for t in map(get_tri, range(1, n_t + 1))
                        ]
                    )
                else:
                    tris_extend(
                        [
                            (t.Value(1) + off_m1, t.Value(2) + off_m1, t.Value(3) + off_m1)
                            for t in map(get_tri, range(1, n_t + 1))
                        ]
                    )
                face_tri_counts.append(n_t)
                v_offset += n_v
                face_idx += 1
        exp.Next()

    if not raw_verts_list or not raw_tris_list:
        raise RuntimeError(f"STEP B-Rep surface triangulation produced zero triangles for {path}")

    raw_verts = np.asarray(raw_verts_list, dtype=np.float64)
    raw_tris = np.asarray(raw_tris_list, dtype=np.int32)
    raw_fids = np.repeat(
        np.arange(face_idx, dtype=np.int32),
        np.asarray(face_tri_counts, dtype=np.int64),
    )

    v_mm, f_tri, tri_fids, surf_vol_mm3, n_open_edges, n_nonmanifold_edges = (
        _weld_and_orient_surface_mesh(
            raw_verts, raw_tris, raw_face_ids=raw_fids, weld_tol_mm=1.0e-7
        )
    )
    if v_mm.shape[0] == 0 or f_tri.shape[0] == 0 or tri_fids is None:
        raise RuntimeError(f"STEP surface mesh became empty after welding/cleaning for {path}")

    vol_rel_err = (
        abs(surf_vol_mm3 - exact_vol_mm3) / max(abs(exact_vol_mm3), 1.0e-12)
        if exact_vol_mm3 > 0.0
        else 0.0
    )
    elapsed_s = time.perf_counter() - t0

    metadata: dict[str, Any] = {
        "step_backend": backend_name,
        "step_path": str(path),
        "valid_brep": valid_brep,
        "solid_count": n_solids,
        "face_count": face_idx,
        "n_raw_vertices": int(raw_verts.shape[0]),
        "n_welded_vertices": int(v_mm.shape[0]),
        "n_triangles": int(f_tri.shape[0]),
        "exact_occt_volume_mm3": float(exact_vol_mm3),
        "surface_mesh_volume_mm3": float(surf_vol_mm3),
        "volume_rel_err": float(vol_rel_err),
        "centroid_mm": [float(c) for c in centroid_mm],
        "bbox_min_mm": [float(x) for x in lo_mm],
        "bbox_max_mm": [float(x) for x in hi_mm],
        "linear_deflection_mm": lin_defl,
        "angular_deflection_rad": ang_defl,
        "n_open_edges": n_open_edges,
        "n_nonmanifold_edges": n_nonmanifold_edges,
        "watertight": bool(
            n_open_edges == 0 and n_nonmanifold_edges == 0 and int(f_tri.shape[0]) >= 4
        ),
        "extract_time_s": float(elapsed_s),
    }
    return v_mm, f_tri, tri_fids, float(exact_vol_mm3), metadata


def extract_step_surface_mesh(
    step_path: str | Path,
    *,
    linear_deflection_mm: float | None = 0.05,
    angular_deflection_rad: float | None = 0.25,
    target_mesh_size_mm: float | None = None,
    check_brep: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Extract a welded, outward-oriented FP64 surface mesh from a STEP file.

    Returns ``(verts_mm, tris, exact_occt_volume_mm3, metadata)``.
    """
    v_mm, f_tri, _, exact_vol, meta = extract_step_surface_mesh_with_faces(
        step_path,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
        target_mesh_size_mm=target_mesh_size_mm,
        check_brep=check_brep,
    )
    return v_mm, f_tri, exact_vol, meta


def extract_step_surface_mesh_from_source(
    step_source: str | Path | bytes | bytearray | memoryview,
    *,
    linear_deflection_mm: float = 0.03,
    angular_deflection_rad: float = 0.20,
    check_brep: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Load a surface mesh from either a STEP file path or an in-memory STEP byte buffer."""
    if isinstance(step_source, (bytes, bytearray, memoryview)):
        with tempfile.TemporaryDirectory(prefix="runout_step_") as tmpdir:
            tmp_path = Path(tmpdir) / "part.step"
            tmp_path.write_bytes(bytes(step_source))
            return extract_step_surface_mesh(
                tmp_path,
                linear_deflection_mm=linear_deflection_mm,
                angular_deflection_rad=angular_deflection_rad,
                check_brep=check_brep,
            )
    return extract_step_surface_mesh(
        Path(step_source),
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
        check_brep=check_brep,
    )


_STEP_POOL: concurrent.futures.ProcessPoolExecutor | None = None
_STEP_POOL_LOCK = threading.Lock()


def _reset_step_pool() -> None:
    global _STEP_POOL
    with _STEP_POOL_LOCK:
        pool = _STEP_POOL
        _STEP_POOL = None
    if pool is not None:
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


atexit.register(_reset_step_pool)


def _step_worker_init() -> None:
    os.environ["RUNOUT_DISABLE_WARP"] = "1"
    try:
        _load_occt()
    except Exception:
        pass


def _extract_step_worker(
    args: tuple[str | bytes, float, float, bool],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    step_source, linear_deflection_mm, angular_deflection_rad, check_brep = args
    return extract_step_surface_mesh_from_source(
        step_source,
        linear_deflection_mm=linear_deflection_mm,
        angular_deflection_rad=angular_deflection_rad,
        check_brep=check_brep,
    )


def _get_step_pool(n_tasks: int) -> concurrent.futures.ProcessPoolExecutor | None:
    """Return a lazy persistent `spawn`-context ProcessPoolExecutor for multi-STEP loading."""
    global _STEP_POOL
    if n_tasks < 2 or step_backend_available() is None:
        return None
    if multiprocessing.current_process().name != "MainProcess":
        return None
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if not main_file or not os.path.isfile(str(main_file)):
        return None

    env_workers = os.environ.get("RUNOUT_STEP_WORKERS")
    if env_workers is None or not env_workers.strip():
        return None
    try:
        max_workers = max(1, int(env_workers.strip()))
    except ValueError:
        return None
    if max_workers <= 1:
        return None

    env_min = os.environ.get("RUNOUT_STEP_MIN_PARALLEL")
    if env_min is not None and env_min.strip():
        try:
            min_cold_tasks = max(2, int(env_min.strip()))
        except ValueError:
            min_cold_tasks = 4
    else:
        min_cold_tasks = 4

    with _STEP_POOL_LOCK:
        if _STEP_POOL is not None:
            return _STEP_POOL
        if n_tasks < min_cold_tasks:
            return None
        try:
            ctx = multiprocessing.get_context("spawn")
            _STEP_POOL = concurrent.futures.ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=ctx,
                initializer=_step_worker_init,
            )
        except Exception:
            _STEP_POOL = None
            return None
        return _STEP_POOL
