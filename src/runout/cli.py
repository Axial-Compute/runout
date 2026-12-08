"""Zero-dependency terminal & agent CLI for runout."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import logging
import math
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from scipy.spatial import cKDTree

from . import __version__
from .assembly import check_assembly_geometry_gpu
from .cpu_bvh import _CpuBvh, _build_cpu_bvh, _cpu_point_in_mesh_parity, _cross3_np
from .distance import (
    _is_chord_tangent_exempt,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_gpu,
)
from .mesh_io import (
    SUPPORTED_MESH_SUFFIXES,
    load_part_from_file,
    overlap_mesh_fp64,
    write_binary_stl,
)
from .mesh_utils import (
    _aabb_gap_batch_f64,
    _aabb_gap_f64,
    _apply_transform_points,
)
from .part import GpuBvhPart
from .runtime import fp64_precision_self_test, resolve_device, warp_available
from .step_io import step_backend_available
from .swept import check_assembly_sequence_gpu, check_removable_gpu
from .types import (
    DEFAULT_WALL_OPENING_MAX_DEG,
    OVERLAP_TOL_MM3,
    PRECISION_PRESETS,
    PairGeometryResult,
    PrecisionPreset,
    resolve_precision_preset,
)
from .wall_thickness import check_wall_thickness_gpu

__all__ = ["main"]

_CANONICAL_PRECISION_NAMES: tuple[str, ...] = ("draft", "standard", "fine", "metrology")

_MAX_CLI_STEPS: int = 2_000_000
_MAX_CLI_WALL_SAMPLES: int = 50_000_000


def _precision_choices() -> tuple[str, ...]:
    ordered: list[str] = [k for k in _CANONICAL_PRECISION_NAMES if k in PRECISION_PRESETS]
    for key in PRECISION_PRESETS:
        if key not in ordered:
            ordered.append(key)
    return tuple(ordered)


_VEC_OR_RANGE_FLAGS: frozenset[str] = frozenset(
    {
        "--dir",
        "--offset-a",
        "--offset-b",
        "--angles",
        "--pivot",
        "--translate",
        "--axis",
        "--rotate-axis",
    }
)

_NAMED_AXES: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


# ---------------------------------------------------------------------------
# Runtime, optional dependency, and stdout-isolation helpers
# ---------------------------------------------------------------------------


def _module_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _has_manifold3d() -> bool:
    return _module_available("manifold3d")


def _step_backend_available() -> str | None:
    for pkg in ("nanocct", "OCP"):
        if pkg in sys.modules and sys.modules[pkg] is None:
            continue
        if _module_available(pkg):
            try:
                if importlib.util.find_spec(f"{pkg}.STEPControl") is not None:
                    return pkg
            except (ImportError, ValueError):
                continue
    # Fallback to step_io's detector if a backend was cached prior to inspection.
    if (
        sys.modules.get("nanocct", True) is not None
        and sys.modules.get("OCP", True) is not None
    ):
        try:
            return step_backend_available()
        except Exception:
            return None
    return None


def _require_manifold3d(feature: str) -> None:
    if not _has_manifold3d():
        raise ImportError(
            f"{feature} requires optional dependency `manifold3d`. "
            'Install with: pip install "runout[boolean]"'
        )


def _require_step_backend(path: Path) -> None:
    if _step_backend_available() is None:
        raise ImportError(
            f"Loading STEP file {path.name!r} requires an OpenCASCADE backend (`nanocct` or `OCP`). "
            'Install with: pip install "runout[step]"'
        )


def _enrich_import_error(exc: ImportError) -> str:
    msg = str(exc)
    low = msg.lower()
    if "manifold3d" in low and "runout[boolean]" not in low:
        return f'{msg}. Install with: pip install "runout[boolean]"'
    if any(tok in low for tok in ("nanocct", "cadquery-ocp", "ocp", "step")) and "runout[step]" not in low:
        return f'{msg}. Install with: pip install "runout[step]"'
    if "mujoco" in low and "runout[mujoco]" not in low:
        return f'{msg}. Install with: pip install "runout[mujoco]"'
    return msg


@contextlib.contextmanager
def _isolated_execution() -> Iterator[TextIO]:
    """Silence Warp startup/JIT logging and isolate backend stdout from CLI output."""
    real_stdout = sys.stdout
    wp_cfg: Any = None
    has_quiet = False
    saved_quiet: Any = None
    has_log_level = False
    saved_log_level: Any = None

    if _module_available("warp"):
        try:
            import warp as wp

            wp_cfg = wp.config
            if hasattr(wp_cfg, "quiet"):
                has_quiet = True
                saved_quiet = wp_cfg.quiet
            wp_cfg.quiet = True
            if hasattr(wp_cfg, "log_level"):
                has_log_level = True
                saved_log_level = wp_cfg.log_level
                wp_cfg.log_level = logging.ERROR
        except Exception:
            wp_cfg = None

    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink):
            yield real_stdout
    finally:
        if wp_cfg is not None:
            try:
                if has_quiet:
                    wp_cfg.quiet = saved_quiet
                if has_log_level:
                    wp_cfg.log_level = saved_log_level
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Formatting, argument preprocessing, and parsing helpers
# ---------------------------------------------------------------------------


def _normalize_device_arg(device: str | None) -> str | None:
    if device is None:
        return None
    val = device.strip()
    if not val or val.lower() == "auto":
        return None
    return val


def _resolve_cli_precision(precision: str | PrecisionPreset | None) -> PrecisionPreset:
    if precision is None:
        return resolve_precision_preset("standard")
    if isinstance(precision, PrecisionPreset):
        return precision
    if not isinstance(precision, str):
        raise ValueError(
            f"precision must be a string, got {type(precision).__name__} ({precision!r})"
        )
    key = precision.strip().lower()
    if key in PRECISION_PRESETS:
        return resolve_precision_preset(key)
    raise ValueError(
        f"Unknown precision preset {precision!r}; expected one of {_precision_choices()}"
    )


def _json_float(val: float | None) -> float | None:
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _json_vec3(vec: Sequence[float] | np.ndarray | None) -> list[float] | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        return None
    return [float(arr[0]), float(arr[1]), float(arr[2])]


def _fmt_float(val: float | None, precision: int = 4) -> str:
    if val is None:
        return "none"
    if not math.isfinite(val):
        return "inf" if val > 0 else "-inf"
    return f"{val:.{precision}f}"


def _fmt_vec3(vec: Sequence[float] | None, precision: int = 4) -> str:
    if vec is None or len(vec) != 3:
        return "none"
    return f"({vec[0]:.{precision}f}, {vec[1]:.{precision}f}, {vec[2]:.{precision}f})"


def _emit_json(payload: dict[str, Any], out: TextIO) -> None:
    print(json.dumps(payload, indent=2, allow_nan=False), file=out)


def _emit_line(text: str = "", out: TextIO | None = None) -> None:
    print(text, file=out if out is not None else sys.stdout)


def _looks_like_negative_vec_or_axis(flag: str, token: str) -> bool:
    if not token.startswith("-") or token.startswith("--") or len(token) < 2:
        return False
    if flag in ("--axis", "--rotate-axis") and token.lower() in _NAMED_AXES:
        return True
    ch = token[1]
    return ch.isdigit() or ch == "."


def _preprocess_argv(argv: Sequence[str]) -> list[str]:
    """Attach negative vector/range values with '=' so argparse accepts `--dir -1,0,0`."""
    raw = list(argv)
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        tok = raw[i]
        if tok == "--":
            out.extend(raw[i:])
            break
        if tok in _VEC_OR_RANGE_FLAGS and (i + 1) < n and _looks_like_negative_vec_or_axis(tok, raw[i + 1]):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def _validate_finite_float(val: Any, name: str, *, min_val: float | None = None, strictly_greater: bool = False) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strictly_greater and not (fval > min_val):
            raise ValueError(f"{name} must be > {min_val:g}, got {val!r}")
        if (not strictly_greater) and not (fval >= min_val):
            raise ValueError(f"{name} must be >= {min_val:g}, got {val!r}")
    return fval


def _system_memory_bytes() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _validate_bounded_count(
    val: Any,
    name: str,
    *,
    max_count: int,
    bytes_per_item: int,
) -> int:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    n = int(val)
    if n < 1:
        raise ValueError(f"{name} must be >= 1, got {val!r}")
    if n > max_count:
        raise ValueError(f"{name} exceeds maximum allowed count ({max_count:,}), got {n:,}")
    total_ram = _system_memory_bytes()
    if total_ram is not None and bytes_per_item > 0:
        max_by_ram = max(1, (total_ram // 4) // bytes_per_item)
        if n > max_by_ram:
            raise ValueError(
                f"{name}={n:,} exceeds safe host memory limit (~{max_by_ram:,} items for available RAM)"
            )
    return n


def _get_manifest_bool(
    mapping: Mapping[str, Any],
    key: str,
    default: bool,
    context: str,
) -> bool:
    if key not in mapping:
        return default
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(
            f"{context}.{key} must be a JSON boolean (true/false), got {type(val).__name__} ({val!r})"
        )
    return val


def _get_manifest_float(
    mapping: Mapping[str, Any],
    key: str,
    default: float | None,
    context: str,
    *,
    allow_none: bool = False,
    min_val: float | None = None,
    strictly_greater: bool = False,
) -> float | None:
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{context}.{key} must be a finite number, got null")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(
            f"{context}.{key} must be a finite number, got {type(val).__name__} ({val!r})"
        )
    return _validate_finite_float(
        val,
        f"{context}.{key}",
        min_val=min_val,
        strictly_greater=strictly_greater,
    )


def _get_manifest_int(
    mapping: Mapping[str, Any],
    key: str,
    default: int | None,
    context: str,
    *,
    allow_none: bool = False,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{context}.{key} must be an integer, got null")
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"{context}.{key} must be an integer, got {type(val).__name__} ({val!r})"
        )
    if min_val is not None and val < min_val:
        raise ValueError(f"{context}.{key} must be >= {min_val}, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{context}.{key} must be <= {max_val}, got {val!r}")
    return val


def _get_manifest_str(
    mapping: Mapping[str, Any],
    key: str,
    default: str | None,
    context: str,
    *,
    allow_none: bool = False,
    non_empty: bool = True,
) -> str | None:
    if key not in mapping:
        return default
    val = mapping[key]
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{context}.{key} must be a string, got null")
    if not isinstance(val, str):
        raise ValueError(
            f"{context}.{key} must be a string, got {type(val).__name__} ({val!r})"
        )
    if non_empty and not val.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return val


def _validate_manifest_pair_list(
    raw: Any,
    field_name: str,
) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        raise ValueError(
            f"{field_name} must be a JSON list of [part_a, part_b] pairs, got {type(raw).__name__} ({raw!r})"
        )
    out: list[tuple[str, str]] = []
    for idx, item in enumerate(raw):
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            or not item[0].strip()
            or not item[1].strip()
        ):
            raise ValueError(
                f"{field_name}[{idx}] must be a 2-element list of non-empty part name strings, got {item!r}"
            )
        out.append((item[0], item[1]))
    return out


def _parse_vec3(raw: str | Sequence[float] | np.ndarray, flag_name: str) -> tuple[float, float, float]:
    if raw is None or isinstance(raw, (bool, int, float, Mapping)):
        raise ValueError(f"{flag_name} must be a 3-element vector or 'x,y,z' string, got {raw!r}")
    if isinstance(raw, str):
        pieces = [tok.strip() for tok in raw.split(",")]
        if len(pieces) != 3:
            raise ValueError(f"{flag_name} must have 3 comma-separated numbers, got {raw!r}")
        try:
            x, y, z = (float(pieces[0]), float(pieces[1]), float(pieces[2]))
        except ValueError as exc:
            raise ValueError(f"{flag_name} contains non-numeric values: {raw!r}") from exc
    else:
        if isinstance(raw, Sequence):
            if any(isinstance(el, bool) or el is None for el in raw):
                raise ValueError(f"{flag_name} must contain 3 finite numbers, got {raw!r}")
        try:
            arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{flag_name} must contain exactly 3 numbers, got {raw!r}") from exc
        if arr.size != 3:
            raise ValueError(f"{flag_name} must contain exactly 3 numbers, got {raw!r}")
        x, y, z = float(arr[0]), float(arr[1]), float(arr[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{flag_name} must contain finite values: {raw!r}")
    return (x, y, z)


def _parse_dir_vec3(raw: str | Sequence[float] | np.ndarray, flag_name: str = "--dir") -> tuple[float, float, float]:
    dx, dy, dz = _parse_vec3(raw, flag_name)
    if math.sqrt(dx * dx + dy * dy + dz * dz) <= 0.0:
        raise ValueError(f"{flag_name} must be a non-zero direction vector")
    return (dx, dy, dz)


def _parse_axis_vec3(raw: str | Sequence[float] | np.ndarray, flag_name: str = "--axis") -> np.ndarray:
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in _NAMED_AXES:
            return np.asarray(_NAMED_AXES[key], dtype=np.float64)
    dx, dy, dz = _parse_dir_vec3(raw, flag_name)
    v = np.array([dx, dy, dz], dtype=np.float64)
    return v / float(np.linalg.norm(v))


def _parse_angles_spec(raw: str | Sequence[float]) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, int, float, Mapping)):
        raise ValueError(f"--angles must be 'start,end,count' or [start, end, count], got {raw!r}")
    if isinstance(raw, str):
        pieces = [tok.strip() for tok in raw.split(",")]
        if len(pieces) != 3:
            raise ValueError(f"--angles must be 'start,end,count' (e.g. 0,360,180), got {raw!r}")
        try:
            start = float(pieces[0])
            end = float(pieces[1])
            count_f = float(pieces[2])
        except ValueError as exc:
            raise ValueError(f"--angles contains non-numeric values: {raw!r}") from exc
    elif isinstance(raw, Sequence):
        seq = list(raw)
        if len(seq) != 3 or any(isinstance(el, bool) or el is None for el in seq):
            raise ValueError(f"angles must have 3 finite elements [start, end, count], got {raw!r}")
        try:
            start = float(seq[0])
            end = float(seq[1])
            count_f = float(seq[2])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"angles contains non-numeric values: {raw!r}") from exc
    else:
        raise ValueError(f"--angles must be 'start,end,count' or [start, end, count], got {raw!r}")

    if not (math.isfinite(start) and math.isfinite(end) and math.isfinite(count_f)):
        raise ValueError(f"--angles values must be finite, got {raw!r}")
    if count_f < 1.0 or count_f > float(_MAX_CLI_STEPS) or float(int(count_f)) != count_f:
        if count_f > float(_MAX_CLI_STEPS) and float(int(count_f)) == count_f:
            _validate_bounded_count(
                int(count_f), "--angles count", max_count=_MAX_CLI_STEPS, bytes_per_item=256
            )
        raise ValueError(f"--angles count must be an integer >= 1, got {raw!r}")
    count = _validate_bounded_count(
        int(count_f), "--angles count", max_count=_MAX_CLI_STEPS, bytes_per_item=256
    )
    if count == 1:
        return np.array([start], dtype=np.float64)
    full_circle = abs(abs(end - start) - 360.0) <= 1.0e-9
    return np.linspace(start, end, count, endpoint=not full_circle, dtype=np.float64)


def _validate_rigid_4x4(mat: Any, label: str = "transform") -> np.ndarray:
    try:
        arr = np.asarray(mat, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite (4, 4) matrix: {exc}") from exc
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a finite (4, 4) matrix, got shape {arr.shape}")
    if float(np.max(np.abs(arr[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1.0e-6:
        raise ValueError(f"{label} must have homogeneous bottom row [0, 0, 0, 1]")
    rot = arr[:3, :3]
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    if ortho_err > 1.0e-4:
        raise ValueError(f"{label} rotation block must be orthonormal (max |R^T R - I|={ortho_err:.3e})")
    det = float(np.linalg.det(rot))
    if det <= 0.0:
        raise ValueError(f"{label} must be a proper rigid transform (det(R) > 0, got {det:.6g})")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_rigid_batch(mats: Any, label: str = "transforms") -> np.ndarray:
    try:
        arr = np.asarray(mats, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must have shape (N, 4, 4): {exc}") from exc
    if arr.ndim == 2 and arr.shape == (4, 4):
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f"{label} must have shape (N, 4, 4), got {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError(f"{label} must contain at least one 4x4 transform")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite entries")
    bot_ref = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if float(np.max(np.abs(arr[:, 3, :] - bot_ref[None, :]))) > 1.0e-6:
        raise ValueError(f"{label} matrices must have homogeneous bottom row [0, 0, 0, 1]")
    rot = arr[:, :3, :3]
    rtr = np.matmul(np.swapaxes(rot, -1, -2), rot)
    ortho_err = float(np.max(np.abs(rtr - np.eye(3, dtype=np.float64)[None, :, :])))
    if ortho_err > 1.0e-4:
        raise ValueError(f"{label} rotation blocks must be orthonormal (max |R^T R - I|={ortho_err:.3e})")
    dets = np.linalg.det(rot)
    if np.any(dets <= 0.0):
        raise ValueError(f"{label} must contain proper rigid transforms (det(R) > 0)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _load_array_from_file(path: Path, preferred_keys: Sequence[str]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Transform file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if suf == ".npz":
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)
            if not keys:
                raise ValueError(f"NPZ archive {path} contains no arrays")
            for k in preferred_keys:
                if k in data.files:
                    return np.asarray(data[k], dtype=np.float64)
            return np.asarray(data[keys[0]], dtype=np.float64)
    if suf == ".json":
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in transform file {path}: {exc}") from exc
        if isinstance(obj, dict):
            for k in preferred_keys:
                if k in obj:
                    return np.asarray(obj[k], dtype=np.float64)
            raise ValueError(
                f"Transform JSON object {path} missing expected keys ({', '.join(preferred_keys)})"
            )
        return np.asarray(obj, dtype=np.float64)
    raise ValueError(f"Unsupported transform file extension {path.suffix!r} (expected .npy, .npz, or .json)")


def _parse_transform_4x4_arg(raw: str | None, label: str) -> np.ndarray | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid inline JSON for {label}: {exc}") from exc
        if isinstance(parsed, dict):
            for k in ("transform", "matrix", "T"):
                if k in parsed:
                    parsed = parsed[k]
                    break
        return _validate_rigid_4x4(parsed, label)
    arr = _load_array_from_file(Path(text), ("transform", "matrix", "T", "transforms", "arr_0"))
    return _validate_rigid_4x4(arr, label)


def _compose_transform_and_offset(
    transform: np.ndarray | None,
    offset: tuple[float, float, float] | None,
) -> np.ndarray | None:
    if transform is None and offset is None:
        return None
    mat = np.eye(4, dtype=np.float64) if transform is None else transform.copy()
    if offset is not None:
        mat[:3, 3] = mat[:3, 3] + np.asarray(offset, dtype=np.float64)
    return np.ascontiguousarray(mat, dtype=np.float64)


def _rotation_matrices_axis_angles(axis_unit: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues rotation matrices (N, 3, 3) in FP64."""
    u = np.asarray(axis_unit, dtype=np.float64).reshape(3)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array(
        [[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]],
        dtype=np.float64,
    )
    K2 = K @ K
    th = np.asarray(angles_rad, dtype=np.float64).reshape(-1)
    sin_t = np.sin(th)[:, None, None]
    one_m_cos = (1.0 - np.cos(th))[:, None, None]
    eye = np.eye(3, dtype=np.float64)[None, :, :]
    return np.ascontiguousarray(eye + sin_t * K[None, :, :] + one_m_cos * K2[None, :, :], dtype=np.float64)


def _build_rotation_sweep_transforms(
    axis_unit: np.ndarray,
    angles_deg: np.ndarray,
    pivot_mm: tuple[float, float, float],
) -> np.ndarray:
    n = int(angles_deg.shape[0])
    rots = _rotation_matrices_axis_angles(axis_unit, np.deg2rad(angles_deg))
    piv = np.asarray(pivot_mm, dtype=np.float64).reshape(3)
    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
    mats[:, :3, :3] = rots
    # T(p) @ R @ T(-p) has translation p - R @ p
    mats[:, :3, 3] = piv[None, :] - np.einsum("nij,j->ni", rots, piv)
    return np.ascontiguousarray(mats, dtype=np.float64)


def _build_translation_sweep_transforms(
    delta_mm: tuple[float, float, float],
    steps: int,
) -> np.ndarray:
    n_steps = _validate_bounded_count(steps, "--steps", max_count=_MAX_CLI_STEPS, bytes_per_item=256)
    delta = np.asarray(delta_mm, dtype=np.float64).reshape(3)
    alphas = np.array([1.0], dtype=np.float64) if n_steps == 1 else np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    mats = np.broadcast_to(np.eye(4, dtype=np.float64), (n_steps, 4, 4)).copy()
    mats[:, :3, 3] = alphas[:, None] * delta[None, :]
    return np.ascontiguousarray(mats, dtype=np.float64)


# ---------------------------------------------------------------------------
# Input loading helpers
# ---------------------------------------------------------------------------


def _expand_input_paths(raw_paths: Sequence[str | Path]) -> list[Path]:
    expanded: list[Path] = []
    for raw in raw_paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")
        if p.is_dir():
            matches = sorted(
                (
                    child
                    for child in p.iterdir()
                    if child.is_file() and child.suffix.lower() in SUPPORTED_MESH_SUFFIXES
                ),
                key=lambda x: x.name,
            )
            if not matches:
                raise ValueError(
                    f"No supported CAD/mesh files ({', '.join(SUPPORTED_MESH_SUFFIXES)}) "
                    f"found in directory: {p}"
                )
            expanded.extend(matches)
        elif p.is_file():
            expanded.append(p)
        else:
            raise ValueError(f"Unsupported input path: {p}")
    if not expanded:
        raise ValueError("No input CAD/mesh files provided")
    return expanded


def _load_single_part(
    path: str | Path,
    *,
    name: str | None = None,
    preset: PrecisionPreset,
    device: str | None = None,
) -> GpuBvhPart:
    fp = Path(path)
    if not fp.is_file():
        raise FileNotFoundError(f"CAD/mesh file not found: {fp}")
    if fp.suffix.lower() in (".step", ".stp"):
        _require_step_backend(fp)
    return load_part_from_file(
        fp,
        name=name,
        linear_deflection_mm=preset.linear_deflection_mm,
        angular_deflection_rad=preset.angular_deflection_rad,
        device=device,
    )


def _load_parts_from_paths(
    raw_paths: Sequence[str | Path],
    *,
    preset: PrecisionPreset,
    device: str | None = None,
) -> dict[str, GpuBvhPart]:
    file_paths = _expand_input_paths(raw_paths)
    reserved_stems = {fp.stem for fp in file_paths}
    parts_map: dict[str, GpuBvhPart] = {}

    for fp in file_paths:
        stem = fp.stem
        if stem not in parts_map:
            part_name = stem
        else:
            idx = 2
            while f"{stem}_{idx}" in parts_map or f"{stem}_{idx}" in reserved_stems:
                idx += 1
            part_name = f"{stem}_{idx}"
        parts_map[part_name] = _load_single_part(
            fp,
            name=part_name,
            preset=preset,
            device=device,
        )
    return parts_map


# ---------------------------------------------------------------------------
# Exact FP64 world-space witness point finder
# ---------------------------------------------------------------------------


@dataclass
class _WitnessMeshCache:
    verts_w: np.ndarray        # (V, 3) float64
    tri_pts: np.ndarray        # (T, 3, 3) float64
    tri_lo: np.ndarray         # (T, 3) float64
    tri_hi: np.ndarray         # (T, 3) float64
    tri_cent: np.ndarray       # (T, 3) float64
    bvh: _CpuBvh
    kd_tree: cKDTree
    pen_pts: np.ndarray        # (V+T, 3) float64
    aabb_min: np.ndarray       # (3,) float64
    aabb_max: np.ndarray       # (3,) float64
    watertight: bool


def _build_witness_cache(
    part: GpuBvhPart,
    transform_4x4: np.ndarray | None = None,
) -> _WitnessMeshCache:
    is_ident = transform_4x4 is None or np.array_equal(transform_4x4, np.eye(4, dtype=np.float64))
    if is_ident:
        verts_w = np.ascontiguousarray(part.verts_mm, dtype=np.float64)
        tri_pts_raw, bvh = part._get_cpu_orig_bvh()
        tri_pts = np.ascontiguousarray(tri_pts_raw, dtype=np.float64)
        pen_pts = part._pen_pts_mm
        aabb_min = part.aabb_min_mm
        aabb_max = part.aabb_max_mm
    else:
        assert transform_4x4 is not None
        verts_w = _apply_transform_points(transform_4x4, part.verts_mm)
        tri_pts = np.ascontiguousarray(verts_w[part.tris], dtype=np.float64)
        bvh = _build_cpu_bvh(tri_pts)
        is_pure_trans = np.array_equal(transform_4x4[:3, :3], np.eye(3, dtype=np.float64))
        if is_pure_trans:
            shift = transform_4x4[:3, 3]
            pen_pts = np.ascontiguousarray(part._pen_pts_mm + shift[None, :], dtype=np.float64)
        else:
            pen_pts = _apply_transform_points(transform_4x4, part._pen_pts_mm)
        aabb_min = verts_w.min(axis=0)
        aabb_max = verts_w.max(axis=0)

    tri_lo = tri_pts.min(axis=1)
    tri_hi = tri_pts.max(axis=1)
    tri_cent = tri_pts.mean(axis=1)
    kd_tree = cKDTree(tri_cent)
    return _WitnessMeshCache(
        verts_w=verts_w,
        tri_pts=tri_pts,
        tri_lo=tri_lo,
        tri_hi=tri_hi,
        tri_cent=tri_cent,
        bvh=bvh,
        kd_tree=kd_tree,
        pen_pts=pen_pts,
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        watertight=bool(part.watertight),
    )


def _seg_seg_closest_points_batch_fp64(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact scale-invariant FP64 closest points between segment pairs `(p1,q1)` and `(p2,q2)`."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    ag = a > 1.0e-30
    eg = e > 1.0e-30
    den = a * e - b * b
    non_par = ag & eg & (den > 1.0e-18 * a * e)
    ia = 1.0 / np.where(ag, a, 1.0)
    ie = 1.0 / np.where(eg, e, 1.0)
    s = np.where(
        non_par,
        np.clip((b * f - c * e) / np.where(non_par, den, 1.0), 0.0, 1.0),
        0.0,
    )
    t = (b * s + f) * ie
    s = np.where(
        t < 0.0,
        np.clip(-c * ia, 0.0, 1.0),
        np.where(t > 1.0, np.clip((b - c) * ia, 0.0, 1.0), s),
    )
    t = np.where(eg, np.clip(t, 0.0, 1.0), 0.0)
    s = np.where(~ag, 0.0, np.where(~eg, np.clip(-c * ia, 0.0, 1.0), s))
    c1 = p1 + s[:, None] * d1
    c2 = p2 + t[:, None] * d2
    diff = c1 - c2
    d2_sq = np.maximum(0.0, (diff * diff).sum(-1))
    return d2_sq, c1, c2


def _pt_tri_closest_points_batch_fp64(
    p: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 squared distance and closest points on triangles `t [N,3,3]` to points `p [N,3]`."""
    n = p.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    a = t[:, 0]
    ab = t[:, 1] - a
    ac = t[:, 2] - a
    ap = p - a
    ed = np.roll(t, -1, axis=1) - t
    ed_sq = np.maximum((ed * ed).sum(-1), 1.0e-30)
    proj_e = np.clip(((p[:, None, :] - t) * ed).sum(-1) / ed_sq, 0.0, 1.0)
    ec = t + proj_e[:, :, None] * ed
    ec_d2 = ((p[:, None, :] - ec) ** 2).sum(-1)
    ar = np.arange(n)
    best_e = np.argmin(ec_d2, axis=1)
    best_d2 = ec_d2[ar, best_e]
    best_q = ec[ar, best_e].copy()

    d00 = (ab * ab).sum(-1)
    d01 = (ab * ac).sum(-1)
    d11 = (ac * ac).sum(-1)
    d20 = (ap * ab).sum(-1)
    d21 = (ap * ac).sum(-1)
    den = d00 * d11 - d01 * d01
    ok = den > 1.0e-26 * (d00 * d11 + 1.0e-30)
    iv = 1.0 / np.where(ok, den, 1.0)
    u = (d11 * d20 - d01 * d21) * iv
    v = (d00 * d21 - d01 * d20) * iv
    in_f = ok & (u > 0.0) & (v > 0.0) & (u + v < 1.0)
    if np.any(in_f):
        idx = np.flatnonzero(in_f)
        qf = a[idx] + u[idx, None] * ab[idx] + v[idx, None] * ac[idx]
        df2 = ((p[idx] - qf) ** 2).sum(-1)
        imp = df2 < best_d2[idx]
        if np.any(imp):
            m = idx[imp]
            best_d2[m] = df2[imp]
            best_q[m] = qf[imp]
    return np.maximum(0.0, best_d2), best_q


def _tri_tri_closest_points_batch_fp64(
    ta: np.ndarray, tb: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 distance and witness points `(dist, pa, pb)` for paired triangles `ta, tb [N,3,3]`."""
    n = ta.shape[0]
    if n == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )
    ii = np.repeat([0, 1, 2], 3)
    jj = np.tile([0, 1, 2], 3)
    d2_9, ca_9, cb_9 = _seg_seg_closest_points_batch_fp64(
        ta[:, ii].reshape(-1, 3),
        ta[:, (ii + 1) % 3].reshape(-1, 3),
        tb[:, jj].reshape(-1, 3),
        tb[:, (jj + 1) % 3].reshape(-1, 3),
    )
    d2_9 = d2_9.reshape(n, 9)
    ca_9 = ca_9.reshape(n, 9, 3)
    cb_9 = cb_9.reshape(n, 9, 3)
    ar = np.arange(n)
    b9 = np.argmin(d2_9, axis=1)
    best_d2 = d2_9[ar, b9].copy()
    best_pa = ca_9[ar, b9].copy()
    best_pb = cb_9[ar, b9].copy()

    # Vertex-to-opposite-triangle interior projections
    for a_is_src, src, dst in ((True, ta, tb), (False, tb, ta)):
        a0 = dst[:, 0]
        ab = dst[:, 1] - a0
        ac = dst[:, 2] - a0
        d00 = (ab * ab).sum(-1)
        d01 = (ab * ac).sum(-1)
        d11 = (ac * ac).sum(-1)
        den = d00 * d11 - d01 * d01
        ok = den > 1.0e-26 * (d00 * d11 + 1.0e-30)
        iv = 1.0 / np.where(ok, den, 1.0)
        ap = src - a0[:, None, :]
        d20 = (ap * ab[:, None, :]).sum(-1)
        d21 = (ap * ac[:, None, :]).sum(-1)
        u = (d11[:, None] * d20 - d01[:, None] * d21) * iv[:, None]
        v = (d00[:, None] * d21 - d01[:, None] * d20) * iv[:, None]
        in_f = ok[:, None] & (u > 0.0) & (v > 0.0) & (u + v < 1.0)
        if np.any(in_f):
            kr, kc = np.nonzero(in_f)
            qf = a0[kr] + u[kr, kc, None] * ab[kr] + v[kr, kc, None] * ac[kr]
            pv = src[kr, kc]
            dsq = ((pv - qf) ** 2).sum(-1)
            for idx_k in range(kr.size):
                r_i = int(kr[idx_k])
                val = float(dsq[idx_k])
                if val < best_d2[r_i]:
                    best_d2[r_i] = val
                    if a_is_src:
                        best_pa[r_i] = pv[idx_k]
                        best_pb[r_i] = qf[idx_k]
                    else:
                        best_pa[r_i] = qf[idx_k]
                        best_pb[r_i] = pv[idx_k]

    # Exact FP64 edge-triangle intersection for overlapping triangle AABBs
    ov = (best_d2 > 0.0) & np.all(
        (ta.max(axis=1) >= tb.min(axis=1) - 1.0e-12)
        & (tb.max(axis=1) >= ta.min(axis=1) - 1.0e-12),
        axis=1,
    )
    rem = np.flatnonzero(ov)
    if rem.size > 0:
        ra = ta[rem]
        rb = tb[rem]
        tr = np.concatenate([rb, rb, rb, ra, ra, ra], axis=0)
        oid = np.tile(rem, 6)
        p0 = np.concatenate([ra[:, 0], ra[:, 1], ra[:, 2], rb[:, 0], rb[:, 1], rb[:, 2]], axis=0)
        p1 = np.concatenate([ra[:, 1], ra[:, 2], ra[:, 0], rb[:, 1], rb[:, 2], rb[:, 0]], axis=0)
        v0, v1, v2 = tr[:, 0], tr[:, 1], tr[:, 2]
        e0 = v1 - v0
        e2_raw = v2 - v0
        n_raw = _cross3_np(e0, e2_raw)
        n_sq = (n_raw * n_raw).sum(-1)
        ok_n = n_sq > 1.0e-30
        inv_n = np.where(ok_n, 1.0 / np.sqrt(np.where(ok_n, n_sq, 1.0)), 0.0)
        n_unit = n_raw * inv_n[:, None]
        h0 = ((p0 - v0) * n_unit).sum(-1)
        h1 = ((p1 - v0) * n_unit).sum(-1)
        tol = 1.0e-11
        dh = h0 - h1
        ok = (
            ok_n
            & ~((h0 > tol) & (h1 > tol))
            & ~((h0 < -tol) & (h1 < -tol))
            & (np.abs(dh) > 1.0e-20)
        )
        if np.any(ok):
            t_param = np.clip(h0[ok] / dh[ok], 0.0, 1.0)
            hit = p0[ok] + t_param[:, None] * (p1[ok] - p0[ok])
            nu = n_unit[ok]
            v0o, v1o, v2o = v0[ok], v1[ok], v2[ok]
            in_plane = np.abs(((hit - v0o) * nu).sum(-1)) <= 1.0e-10
            tol_sq = tol * tol
            e0o = e0[ok]
            d0 = (_cross3_np(e0o, hit - v0o) * nu).sum(-1)
            ok0 = (d0 >= 0.0) | (d0 * d0 <= tol_sq * (e0o * e0o).sum(-1))
            e1o = v2o - v1o
            d1 = (_cross3_np(e1o, hit - v1o) * nu).sum(-1)
            ok1 = (d1 >= 0.0) | (d1 * d1 <= tol_sq * (e1o * e1o).sum(-1))
            e2o = v0o - v2o
            d2 = (_cross3_np(e2o, hit - v2o) * nu).sum(-1)
            ok2 = (d2 >= 0.0) | (d2 * d2 <= tol_sq * (e2o * e2o).sum(-1))
            hit_mask = in_plane & ok0 & ok1 & ok2
            if np.any(hit_mask):
                hit_oids = oid[ok][hit_mask]
                hit_pts = hit[hit_mask]
                for idx_h in range(hit_oids.size):
                    r_i = int(hit_oids[idx_h])
                    best_d2[r_i] = 0.0
                    best_pa[r_i] = hit_pts[idx_h]
                    best_pb[r_i] = hit_pts[idx_h]

    return np.sqrt(np.maximum(0.0, best_d2)), best_pa, best_pb


def _cpu_points_to_mesh_closest_fp64(
    pts: np.ndarray,
    cache: _WitnessMeshCache,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 distance and closest surface point on `cache` for each query point in `pts`."""
    n_p = int(pts.shape[0])
    if n_p == 0 or cache.tri_pts.shape[0] == 0:
        return np.full(n_p, np.inf, dtype=np.float64), np.zeros((n_p, 3), dtype=np.float64)

    _, nn = cache.kd_tree.query(pts, k=1)
    best_d2, best_q = _pt_tri_closest_points_batch_fp64(pts, cache.tri_pts[nn])
    best_d = np.sqrt(best_d2)

    bvh = cache.bvh
    qi = np.arange(n_p, dtype=np.int32)
    ni = np.zeros(n_p, dtype=np.int32)
    b_lo, b_hi = bvh.bbox_lo, bvh.bbox_hi
    while qi.size > 0:
        gap = _aabb_gap_batch_f64(pts[qi], pts[qi], b_lo[ni], b_hi[ni])
        keep = gap <= best_d[qi] + 1.0e-12
        qi = qi[keep]
        ni = ni[keep]
        if qi.size == 0:
            break
        lf = bvh.leaf_count[ni] > 0
        if np.any(lf):
            q_lf = qi[lf]
            n_lf = ni[lf]
            cnt = bvh.leaf_count[n_lf]
            rq = np.repeat(q_lf, cnt)
            offsets = np.arange(rq.size, dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            rt = bvh.order[np.repeat(bvh.leaf_start[n_lf], cnt) + offsets]
            d2, q_cand = _pt_tri_closest_points_batch_fp64(pts[rq], cache.tri_pts[rt])
            imp = d2 < best_d2[rq]
            if np.any(imp):
                rq_i = rq[imp]
                d2_i = d2[imp]
                q_i = q_cand[imp]
                order = np.argsort(d2_i, kind="mergesort")
                rq_s = rq_i[order]
                d2_s = d2_i[order]
                q_s = q_i[order]
                uniq_q, first = np.unique(rq_s, return_index=True)
                still_imp = d2_s[first] < best_d2[uniq_q]
                if np.any(still_imp):
                    m = uniq_q[still_imp]
                    f = first[still_imp]
                    best_d2[m] = d2_s[f]
                    best_q[m] = q_s[f]
                    best_d[m] = np.sqrt(np.maximum(0.0, best_d2[m]))
        if np.any(~lf):
            qi = np.concatenate([qi[~lf], qi[~lf]])
            ni = np.concatenate([bvh.left[ni[~lf]], bvh.right[ni[~lf]]])
        else:
            break
    return best_d, best_q


def _dual_bvh_closest_points_fp64(
    ca: _WitnessMeshCache,
    cb: _WitnessMeshCache,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact FP64 dual-BVH minimum-distance witness points `(dist, pt_a, pt_b)`."""
    if ca.tri_pts.shape[0] == 0 or cb.tri_pts.shape[0] == 0:
        z = np.zeros(3, dtype=np.float64)
        return float("inf"), z, z

    # Seed tight upper bound via nearest centroid pairs
    n_ta = int(ca.tri_cent.shape[0])
    sa_idx = np.arange(0, n_ta, max(1, n_ta // 256), dtype=np.int32)
    dc, nn = cb.kd_tree.query(ca.tri_cent[sa_idx], k=1)
    top = np.argsort(dc)[: min(32, sa_idx.size)]
    d_seed, pa_seed, pb_seed = _tri_tri_closest_points_batch_fp64(
        ca.tri_pts[sa_idx[top]], cb.tri_pts[nn[top]]
    )
    i0 = int(np.argmin(d_seed))
    best_d = float(d_seed[i0])
    best_pa = pa_seed[i0].copy()
    best_pb = pb_seed[i0].copy()
    if best_d == 0.0:
        return 0.0, best_pa, best_pb

    alo, ahi = ca.bvh.bbox_lo, ca.bvh.bbox_hi
    blo, bhi = cb.bvh.bbox_lo, cb.bvh.bbox_hi
    ext_a = (ahi - alo).max(axis=1)
    ext_b = (bhi - blo).max(axis=1)

    na = np.zeros(1, dtype=np.int32)
    nb = np.zeros(1, dtype=np.int32)

    while na.size > 0:
        ngap = _aabb_gap_batch_f64(alo[na], ahi[na], blo[nb], bhi[nb])
        keep = ngap <= best_d + 1.0e-12
        na = na[keep]
        nb = nb[keep]
        if na.size == 0:
            break
        la = ca.bvh.leaf_count[na] > 0
        lb = cb.bvh.leaf_count[nb] > 0
        both = la & lb
        if np.any(both):
            lna, lnb = na[both], nb[both]
            ca_n = ca.bvh.leaf_count[lna]
            cb_n = cb.bvh.leaf_count[lnb]
            prod = ca_n * cb_n
            rep = np.repeat(np.arange(lna.size, dtype=np.int32), prod)
            loc = np.arange(rep.size, dtype=np.int32) - np.repeat(np.cumsum(prod) - prod, prod)
            ia = ca.bvh.order[ca.bvh.leaf_start[lna[rep]] + loc // cb_n[rep]]
            ib = cb.bvh.order[cb.bvh.leaf_start[lnb[rep]] + loc % cb_n[rep]]
            tgap = _aabb_gap_batch_f64(ca.tri_lo[ia], ca.tri_hi[ia], cb.tri_lo[ib], cb.tri_hi[ib])
            kt = tgap <= best_d + 1.0e-12
            if np.any(kt):
                ia_k, ib_k = ia[kt], ib[kt]
                dt, pa_k, pb_k = _tri_tri_closest_points_batch_fp64(
                    ca.tri_pts[ia_k], cb.tri_pts[ib_k]
                )
                j_min = int(np.argmin(dt))
                dmin = float(dt[j_min])
                if dmin < best_d:
                    best_d = dmin
                    best_pa = pa_k[j_min].copy()
                    best_pb = pb_k[j_min].copy()
                    if best_d == 0.0:
                        return 0.0, best_pa, best_pb
        if np.any(~both):
            rna, rnb = na[~both], nb[~both]
            rla, rlb = la[~both], lb[~both]
            sp = (~rla) & (rlb | (ext_a[rna] >= ext_b[rnb]))
            na = np.concatenate([ca.bvh.left[rna[sp]], ca.bvh.right[rna[sp]], rna[~sp], rna[~sp]])
            nb = np.concatenate([rnb[sp], rnb[sp], cb.bvh.left[rnb[~sp]], cb.bvh.right[rnb[~sp]]])
        else:
            break

    return best_d, best_pa, best_pb


def _deepest_penetration_witness_fp64(
    ca: _WitnessMeshCache,
    cb: _WitnessMeshCache,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Find exact deepest interior penetration witness `(depth_mm, point_a_mm, point_b_mm)`."""
    best_depth = 0.0
    best_pa: np.ndarray | None = None
    best_pb: np.ndarray | None = None

    if _aabb_gap_f64(ca.aabb_min, ca.aabb_max, cb.aabb_min, cb.aabb_max) > 1.0e-9:
        return 0.0, None, None

    # Points of A inside watertight B
    if cb.watertight and ca.pen_pts.shape[0] > 0:
        in_box = np.all(
            (ca.pen_pts >= cb.aabb_min - 1.0e-9) & (ca.pen_pts <= cb.aabb_max + 1.0e-9),
            axis=1,
        )
        if np.any(in_box):
            cand_a = ca.pen_pts[in_box]
            inside = _cpu_point_in_mesh_parity(cand_a, cb.tri_pts, cb.bvh)
            if np.any(inside):
                in_pts = cand_a[inside]
                dists, q_on_b = _cpu_points_to_mesh_closest_fp64(in_pts, cb)
                idx = int(np.argmax(dists))
                d_val = float(dists[idx])
                if d_val > best_depth:
                    best_depth = d_val
                    best_pa = in_pts[idx].copy()
                    best_pb = q_on_b[idx].copy()

    # Points of B inside watertight A
    if ca.watertight and cb.pen_pts.shape[0] > 0:
        in_box = np.all(
            (cb.pen_pts >= ca.aabb_min - 1.0e-9) & (cb.pen_pts <= ca.aabb_max + 1.0e-9),
            axis=1,
        )
        if np.any(in_box):
            cand_b = cb.pen_pts[in_box]
            inside = _cpu_point_in_mesh_parity(cand_b, ca.tri_pts, ca.bvh)
            if np.any(inside):
                in_pts = cand_b[inside]
                dists, q_on_a = _cpu_points_to_mesh_closest_fp64(in_pts, ca)
                idx = int(np.argmax(dists))
                d_val = float(dists[idx])
                if d_val > best_depth:
                    best_depth = d_val
                    best_pa = q_on_a[idx].copy()
                    best_pb = in_pts[idx].copy()

    return best_depth, best_pa, best_pb


def _compute_witness_points_fp64(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    transform_a: np.ndarray | None = None,
    transform_b: np.ndarray | None = None,
    is_penetrating: bool = False,
    max_penetration_mm: float = 0.0,
    cache_map: dict[str, _WitnessMeshCache] | None = None,
) -> tuple[list[float] | None, list[float] | None]:
    """Compute exact world-space FP64 witness points `(point_a_mm, point_b_mm)`."""
    if cache_map is not None and transform_a is None:
        ca = cache_map.get(part_a.name)
        if ca is None:
            ca = _build_witness_cache(part_a)
            cache_map[part_a.name] = ca
    else:
        ca = _build_witness_cache(part_a, transform_a)

    if cache_map is not None and transform_b is None:
        cb = cache_map.get(part_b.name)
        if cb is None:
            cb = _build_witness_cache(part_b)
            cache_map[part_b.name] = cb
    else:
        cb = _build_witness_cache(part_b, transform_b)

    if is_penetrating and max_penetration_mm > 0.0:
        depth, pa_pen, pb_pen = _deepest_penetration_witness_fp64(ca, cb)
        if depth > 0.0 and pa_pen is not None and pb_pen is not None:
            return _json_vec3(pa_pen), _json_vec3(pb_pen)

    _, pa_surf, pb_surf = _dual_bvh_closest_points_fp64(ca, cb)
    return _json_vec3(pa_surf), _json_vec3(pb_surf)


# ---------------------------------------------------------------------------
# Clash STL export helper
# ---------------------------------------------------------------------------


def _export_clash_stl_for_pairs(
    export_path: str | Path,
    pair_specs: Sequence[tuple[GpuBvhPart, GpuBvhPart, np.ndarray | None, np.ndarray | None]],
) -> dict[str, Any] | None:
    if not pair_specs:
        return None
    _require_manifold3d("--export-clash")

    all_v: list[np.ndarray] = []
    all_t: list[np.ndarray] = []
    skipped: list[dict[str, str]] = []
    v_offset = 0
    total_vol = 0.0
    n_exported = 0

    for part_a, part_b, ta, tb in pair_specs:
        pa_eval = part_a
        pb_eval = part_b
        if ta is not None and not np.array_equal(ta, np.eye(4, dtype=np.float64)):
            pa_eval = GpuBvhPart.from_mesh(
                part_a.name,
                _apply_transform_points(ta, part_a.verts_mm),
                part_a.tris,
                device="numpy",
            )
        if tb is not None and not np.array_equal(tb, np.eye(4, dtype=np.float64)):
            pb_eval = GpuBvhPart.from_mesh(
                part_b.name,
                _apply_transform_points(tb, part_b.verts_mm),
                part_b.tris,
                device="numpy",
            )
        try:
            v_cl, t_cl, vol_cl = overlap_mesh_fp64(pa_eval, pb_eval)
        except ValueError as exc:
            skipped.append(
                {
                    "part_a": part_a.name,
                    "part_b": part_b.name,
                    "reason": str(exc),
                }
            )
            continue
        if t_cl.shape[0] > 0:
            all_v.append(v_cl)
            all_t.append(t_cl + np.int32(v_offset))
            v_offset += int(v_cl.shape[0])
            total_vol += vol_cl
            n_exported += 1

    if not all_t:
        if skipped:
            return {
                "path": None,
                "n_pairs": 0,
                "n_triangles": 0,
                "volume_mm3": 0.0,
                "skipped": skipped,
            }
        return None

    merged_v = np.ascontiguousarray(np.vstack(all_v), dtype=np.float64)
    merged_t = np.ascontiguousarray(np.vstack(all_t), dtype=np.int32)
    out_path = write_binary_stl(
        export_path,
        merged_v,
        merged_t,
        header=f"runout clashes ({n_exported} pairs)",
    )
    return {
        "path": str(out_path),
        "n_pairs": n_exported,
        "n_triangles": int(merged_t.shape[0]),
        "volume_mm3": _json_float(total_vol),
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Reusable core runners (shared between standalone commands and `verify`)
# ---------------------------------------------------------------------------


def _run_static_check(
    parts_map: dict[str, GpuBvhPart],
    *,
    min_clearance: float = 0.0,
    max_dist: float | None = None,
    only_failures: bool = False,
    top: int | None = None,
    all_witnesses: bool = False,
    export_clash: str | Path | None = None,
    no_volume: bool = False,
    skip_pairs: Sequence[tuple[str, str]] = (),
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> tuple[bool, dict[str, Any], str]:
    min_clr_req = _validate_finite_float(min_clearance, "--min-clearance", min_val=0.0)
    max_dist_req: float | None = None
    if max_dist is not None:
        max_dist_req = _validate_finite_float(max_dist, "--max-dist", min_val=0.0)
        if min_clr_req > max_dist_req + 1.0e-12:
            raise ValueError(
                f"--max-dist ({max_dist_req:g}) must be >= --min-clearance ({min_clr_req:g})"
            )
    if top is not None and int(top) < 1:
        raise ValueError(f"--top must be >= 1, got {top!r}")
    if export_clash is not None:
        _require_manifold3d("--export-clash")

    has_m3d = _has_manifold3d()
    use_volume = (not no_volume) and has_m3d

    t0 = time.perf_counter()
    res = check_assembly_geometry_gpu(
        parts_map,
        min_clearance_mm=min_clr_req,
        max_dist_mm=max_dist_req,
        skip_pairs=skip_pairs,
        precision=preset,
        compute_overlap_volume=use_volume,
        device=dev_arg,
    )

    # Refine deferred far pairs capped at 0.25 mm when multiple pairs have
    # overlapping AABBs so min_clearance_mm and per-pair distances are exact.
    pairs_list = list(res.pairs)
    bvh_cap = max(min_clr_req, 0.05, 0.25)
    if max_dist_req is None or max_dist_req > bvh_cap + 1.0e-7:
        capped_idx = [
            idx
            for idx, p in enumerate(pairs_list)
            if p.passed
            and p.decided_by in ("gpu_bvh", "cpu_bvh")
            and p.max_penetration_mm == 0.0
            and abs(p.min_distance_mm - bvh_cap) <= 1.0e-7
        ]
        if capped_idx:
            refine_objs = [
                (parts_map[pairs_list[idx].part_a], parts_map[pairs_list[idx].part_b])
                for idx in capped_idx
            ]
            refined = pair_distance_batch_gpu(
                refine_objs,
                check_penetration=False,
                max_dist_mm=max_dist_req,
                exact=True,
            )
            for idx, dr in zip(capped_idx, refined):
                prev = pairs_list[idx]
                d_val = float(dr.min_distance_mm)
                p_ok = min_clr_req <= 0.0 or d_val >= min_clr_req - 1.0e-6
                pairs_list[idx] = PairGeometryResult(
                    part_a=prev.part_a,
                    part_b=prev.part_b,
                    passed=p_ok,
                    min_distance_mm=d_val,
                    max_penetration_mm=prev.max_penetration_mm,
                    signed_clearance_mm=d_val,
                    overlap_mm3=prev.overlap_mm3,
                    decided_by=prev.decided_by,
                )

    # Enforce fail-closed safety contract: never let a non-watertight or NaN/None boolean
    # result override a BVH-detected penetration into PASS / signed_clearance_mm = 0.0.
    normalized_pairs: list[tuple[PairGeometryResult, float | None]] = []
    for p in pairs_list:
        pa_obj = parts_map[p.part_a]
        pb_obj = parts_map[p.part_b]
        both_wt = bool(pa_obj.watertight) and bool(pb_obj.watertight)
        raw_ov = p.overlap_mm3
        ov_finite = (raw_ov is not None) and math.isfinite(float(raw_ov))
        is_chord_tangent = "(chord_tangent)" in p.decided_by
        is_pen_bvh = (
            (p.max_penetration_mm > 0.0)
            or (p.signed_clearance_mm < 0.0)
            or ("+manifold3d" in p.decided_by)
            or ("penetrating" in p.decided_by)
            or ("non_watertight" in p.decided_by)
        )
        if is_pen_bvh and not is_chord_tangent:
            if (not both_wt) or (not ov_finite):
                s_clr = (
                    -float(p.max_penetration_mm)
                    if p.max_penetration_mm > 0.0
                    else min(float(p.signed_clearance_mm), 0.0)
                )
                decided = (
                    p.decided_by.replace("+manifold3d", "(bvh_penetrating)")
                    if "+manifold3d" in p.decided_by
                    else p.decided_by
                )
                p_fixed = PairGeometryResult(
                    part_a=p.part_a,
                    part_b=p.part_b,
                    passed=False,
                    min_distance_mm=p.min_distance_mm,
                    max_penetration_mm=p.max_penetration_mm,
                    signed_clearance_mm=s_clr,
                    overlap_mm3=0.0,
                    decided_by=decided,
                )
                normalized_pairs.append((p_fixed, None))
            else:
                normalized_pairs.append((p, float(raw_ov)))
        else:
            normalized_pairs.append((p, float(raw_ov) if ov_finite else None))

    passed_all = (
        all(p.passed for p, _ in normalized_pairs)
        and all(k.passed for k in res.keepout_clearances)
        and all(c.passed for c in res.coaxial_results)
        and (len(res.single_component_violations) == 0)
    )

    clash_export_info: dict[str, Any] | None = None
    if export_clash is not None:
        colliding_specs = [
            (parts_map[p.part_a], parts_map[p.part_b], None, None)
            for p, ov_out in normalized_pairs
            if (not p.passed)
            and (
                (ov_out is not None and ov_out > 0.0)
                or (p.max_penetration_mm > 0.0)
                or (p.signed_clearance_mm <= 0.0)
            )
        ]
        clash_export_info = _export_clash_stl_for_pairs(export_clash, colliding_specs)

    n_pairs_failed = sum(1 for p, _ in normalized_pairs if not p.passed)

    # Sort failures & tightest clearances first for deterministic reporting and --top N
    ordered_indices = sorted(
        range(len(normalized_pairs)),
        key=lambda i: (
            bool(normalized_pairs[i][0].passed),
            float(normalized_pairs[i][0].signed_clearance_mm),
            normalized_pairs[i][0].part_a,
            normalized_pairs[i][0].part_b,
        ),
    )
    selected_indices = (
        [i for i in ordered_indices if not normalized_pairs[i][0].passed]
        if only_failures
        else ordered_indices
    )
    if top is not None:
        selected_indices = selected_indices[: int(top)]

    effective_clearances = [float(p.signed_clearance_mm) for p, _ in normalized_pairs]
    witness_cache: dict[str, _WitnessMeshCache] = {}
    pairs_payload: list[dict[str, Any]] = []
    _DEFAULT_WITNESS_TOP_K = 10
    for rank_idx, orig_idx in enumerate(selected_indices):
        p, ov_out = normalized_pairs[orig_idx]
        is_far_culled = (
            p.decided_by == "aabb_bound"
            and max_dist_req is not None
            and p.min_distance_mm > max_dist_req + 1.0e-9
        )
        need_witness = bool(all_witnesses) or (not p.passed) or (
            rank_idx < _DEFAULT_WITNESS_TOP_K and not is_far_culled
        )
        is_pen = (
            (p.max_penetration_mm > 0.0)
            or (p.signed_clearance_mm < 0.0)
            or (ov_out is not None and ov_out > 0.0)
        )
        if not need_witness:
            pt_a, pt_b = None, None
        else:
            pt_a, pt_b = _compute_witness_points_fp64(
                parts_map[p.part_a],
                parts_map[p.part_b],
                is_penetrating=is_pen,
                max_penetration_mm=p.max_penetration_mm,
                cache_map=witness_cache,
            )

        min_dist_rep = float(p.min_distance_mm)
        signed_clr_rep = float(p.signed_clearance_mm)
        # Keep min_distance_mm / signed_clearance_mm strictly consistent with
        # exact FP64 witness points whenever witnesses were computed for aabb_bound pairs.
        if p.decided_by == "aabb_bound" and (not is_pen) and pt_a is not None and pt_b is not None:
            d_exact = math.sqrt(
                (pt_a[0] - pt_b[0]) ** 2
                + (pt_a[1] - pt_b[1]) ** 2
                + (pt_a[2] - pt_b[2]) ** 2
            )
            min_dist_rep = d_exact
            signed_clr_rep = d_exact
            effective_clearances[orig_idx] = d_exact

        pairs_payload.append(
            {
                "part_a": p.part_a,
                "part_b": p.part_b,
                "passed": bool(p.passed),
                "min_distance_mm": _json_float(min_dist_rep),
                "max_penetration_mm": _json_float(p.max_penetration_mm),
                "signed_clearance_mm": _json_float(signed_clr_rep),
                "overlap_mm3": _json_float(ov_out),
                "decided_by": p.decided_by,
                "point_a_mm": pt_a,
                "point_b_mm": pt_b,
            }
        )

    min_clr_all = min(effective_clearances, default=float("inf"))
    finite_ovs = [ov for _, ov in normalized_pairs if ov is not None and math.isfinite(ov)]
    has_unknown_pen_ov = any((not p.passed) and (ov is None) for p, ov in normalized_pairs)
    max_ov_num = max(finite_ovs, default=0.0)
    max_ov_out: float | None = max_ov_num if (max_ov_num > 0.0 or not has_unknown_pen_ov) else None

    wall_ms = (time.perf_counter() - t0) * 1.0e3
    problems = [
        f"Pair ({p.part_a}, {p.part_b}): clearance={p.signed_clearance_mm:.4f} mm, "
        f"overlap={_fmt_float(ov_out)} mm^3 ({p.decided_by})"
        for p, ov_out in normalized_pairs
        if not p.passed
    ]
    for sc in res.single_component_violations:
        problems.append(f"Part {sc}: disconnected components ({res.part_components.get(sc)})")

    payload: dict[str, Any] = {
        "command": "check",
        "passed": bool(passed_all),
        "device": res.device,
        "precision": preset.name,
        "min_clearance_required_mm": float(min_clr_req),
        "max_dist_mm": _json_float(max_dist_req),
        "manifold3d_available": has_m3d,
        "n_parts": len(parts_map),
        "parts": list(parts_map.keys()),
        "n_pairs_total": res.n_pairs_total,
        "n_pairs_failed": n_pairs_failed,
        "n_pairs_shown": len(pairs_payload),
        "n_pairs_bvh": res.n_pairs_bvh,
        "n_pairs_boolean": res.n_pairs_boolean,
        "min_clearance_mm": _json_float(min_clr_all),
        "max_overlap_mm3": _json_float(max_ov_out),
        "wall_ms": _json_float(wall_ms),
        "single_component_violations": list(res.single_component_violations),
        "pairs": pairs_payload,
        "problems": problems,
        "clash_export": clash_export_info,
    }
    summary = (
        f"min_clr={_fmt_float(min_clr_all)} mm, "
        f"overlap={_fmt_float(max_ov_out)} mm^3, "
        f"fails={n_pairs_failed}/{res.n_pairs_total}"
    )
    return passed_all, payload, summary


def _normalize_sequence_steps(
    raw_steps: Sequence[Mapping[str, Any]],
    *,
    default_travel_mm: float = 200.0,
) -> list[dict[str, Any]]:
    steps_out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_steps):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Sequence step {idx + 1} must be a JSON object")
        step_dict: dict[str, Any] = {}
        if "id" in raw:
            step_dict["id"] = str(raw["id"])
        elif "step_id" in raw:
            step_dict["id"] = str(raw["step_id"])
        else:
            step_dict["id"] = f"{idx + 1:03d}"

        raw_parts = raw.get("parts")
        if raw_parts is None:
            raw_parts = raw.get("moving")
        if raw_parts is None and "part" in raw:
            raw_parts = [raw["part"]]
        if isinstance(raw_parts, str):
            parts_list = [tok.strip() for tok in raw_parts.split(",") if tok.strip()]
        elif isinstance(raw_parts, list):
            if any(not isinstance(p, str) or not p.strip() for p in raw_parts):
                raise ValueError(f"Sequence step {idx + 1} 'parts' must contain non-empty strings")
            parts_list = list(raw_parts)
        else:
            raise ValueError(f"Sequence step {idx + 1} missing valid 'parts' list")
        if not parts_list:
            raise ValueError(f"Sequence step {idx + 1} has empty 'parts' list")
        step_dict["parts"] = parts_list

        if "outward" in raw:
            step_dict["outward"] = _parse_dir_vec3(raw["outward"], f"step[{idx + 1}].outward")
        elif "direction" in raw:
            step_dict["direction"] = _parse_dir_vec3(raw["direction"], f"step[{idx + 1}].direction")
        elif "dir" in raw:
            step_dict["outward"] = _parse_dir_vec3(raw["dir"], f"step[{idx + 1}].dir")
        else:
            raise ValueError(f"Sequence step {idx + 1} requires 'outward' or 'direction'")

        if "travel_mm" in raw:
            step_dict["travel_mm"] = _get_manifest_float(
                raw, "travel_mm", None, f"step[{idx + 1}]", min_val=0.0, strictly_greater=True
            )
        elif "travel" in raw:
            step_dict["travel_mm"] = _get_manifest_float(
                raw, "travel", None, f"step[{idx + 1}]", min_val=0.0, strictly_greater=True
            )
        else:
            step_dict["travel_mm"] = _validate_finite_float(
                default_travel_mm, f"step[{idx + 1}].travel_mm", min_val=0.0, strictly_greater=True
            )

        if "sliding" in raw and raw["sliding"] is not None:
            sl = raw["sliding"]
            if isinstance(sl, str):
                step_dict["sliding"] = [sl]
            elif isinstance(sl, list) and all(isinstance(s, str) and s.strip() for s in sl):
                step_dict["sliding"] = list(sl)
            else:
                raise ValueError(f"step[{idx + 1}].sliding must be a string or list of strings")
        if "sliding_step_mm" in raw and raw["sliding_step_mm"] is not None:
            step_dict["sliding_step_mm"] = _get_manifest_float(
                raw, "sliding_step_mm", None, f"step[{idx + 1}]", min_val=0.0, strictly_greater=True
            )
        steps_out.append(step_dict)
    return steps_out


def _run_sequence_check(
    parts_map: dict[str, GpuBvhPart],
    *,
    raw_steps: Sequence[Mapping[str, Any]],
    min_clearance: float = 0.0,
    default_travel: float = 200.0,
    welds: Sequence[Sequence[str]] | None = None,
    stop_on_first_failure: bool = False,
    manifest_label: str | None = None,
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> tuple[bool, dict[str, Any], str]:
    min_clr = _validate_finite_float(min_clearance, "--min-clearance", min_val=0.0)
    _validate_finite_float(default_travel, "--travel", min_val=0.0, strictly_greater=True)
    steps_norm = _normalize_sequence_steps(raw_steps, default_travel_mm=default_travel)

    try:
        res = check_assembly_sequence_gpu(
            parts_map,
            steps_norm,
            min_clearance_mm=min_clr,
            chord_penetration_guard=preset.chord_penetration_guard,
            welds=welds,
            stop_on_first_failure=stop_on_first_failure,
            device=dev_arg,
        )
    except ModuleNotFoundError as exc:
        if "manifold3d" in str(exc).lower():
            raise ImportError(
                "Final-position overlap check in sequence requires `manifold3d`. "
                'Install with: pip install "runout[boolean]"'
            ) from exc
        raise

    if res.status == "checker_error":
        detail = "; ".join(res.problems) if res.problems else "Sequence checker error"
        raise ValueError(detail)

    n_steps = len(res.per_step)
    n_passed = sum(1 for s in res.per_step if s.passed)
    n_failed = n_steps - n_passed
    active_dev = next(iter(parts_map.values())).device if parts_map else resolve_device(dev_arg)

    payload: dict[str, Any] = {
        "command": "sequence",
        "passed": bool(res.passed),
        "status": res.status,
        "device": active_dev,
        "precision": preset.name,
        "manifest": manifest_label,
        "min_clearance_required_mm": float(min_clr),
        "stop_on_first_failure": bool(stop_on_first_failure),
        "n_steps": n_steps,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "first_blocked_step": res.first_blocked_step,
        "blocked_by": res.blocked_by,
        "min_gap_mm": _json_float(res.min_gap_mm),
        "failure_t_mm": _json_float(res.failure_t_mm),
        "n_evals": res.n_evals,
        "gpu_evals": res.gpu_evals,
        "wall_ms": _json_float(res.wall_ms),
        "problems": list(res.problems),
        "steps": [
            {
                "step": st.step,
                "step_id": st.step_id,
                "passed": bool(st.passed),
                "status": st.status,
                "reason": st.reason,
                "moving": list(st.moving),
                "placed": list(st.placed),
                "outward": _json_vec3(st.outward),
                "blocked_by": st.blocked_by,
                "min_gap_mm": _json_float(st.min_gap_mm),
                "failure_t_mm": _json_float(st.failure_t_mm),
                "certified_travel_mm": _json_float(st.certified_travel_mm),
                "n_evals": st.n_evals,
                "gpu_evals": st.gpu_evals,
                "wall_ms": _json_float(st.wall_ms),
                "note": st.note,
            }
            for st in res.per_step
        ],
    }
    n_sampled_notes = sum(1 for st in res.per_step if st.passed and st.note)
    summary = f"{n_passed}/{n_steps} steps passed, min_gap={_fmt_float(res.min_gap_mm)} mm"
    if n_sampled_notes > 0:
        summary += f" ({n_sampled_notes} sampled-only)"
    return bool(res.passed), payload, summary


def _run_poses_check(
    part_a: GpuBvhPart,
    part_b: GpuBvhPart,
    *,
    transforms_a: np.ndarray,
    transforms_b: np.ndarray | None = None,
    mode: str,
    min_clearance: float = 0.0,
    max_dist: float | None = None,
    preset: PrecisionPreset,
) -> tuple[bool, dict[str, Any], str]:
    min_clr = _validate_finite_float(min_clearance, "--min-clearance", min_val=0.0)
    max_dist_req: float | None = None
    if max_dist is not None:
        max_dist_req = _validate_finite_float(max_dist, "--max-dist", min_val=0.0)
        if min_clr > max_dist_req + 1.0e-12:
            raise ValueError(
                f"--max-dist ({max_dist_req:g}) must be >= --min-clearance ({min_clr:g})"
            )

    ta_arr = _validate_rigid_batch(transforms_a, "transforms")
    tb_arr: np.ndarray | None = None
    if transforms_b is not None:
        tb_arr = _validate_rigid_batch(transforms_b, "transforms_b")
        if tb_arr.shape[0] != ta_arr.shape[0]:
            raise ValueError(
                f"transforms_b count ({tb_arr.shape[0]}) must match transforms count ({ta_arr.shape[0]})"
            )

    t0 = time.perf_counter()
    results = pair_distance_poses_gpu(
        part_a,
        part_b,
        ta_arr,
        transforms_b=tb_arr,
        max_dist_mm=max_dist_req,
        exact=True,
        check_penetration=True,
        compute_overlap_volume=False,
    )
    elapsed_s = time.perf_counter() - t0
    elapsed_ms = elapsed_s * 1.0e3

    n_poses = len(results)
    failed_indices: list[int] = []
    worst_idx = 0
    worst_key = (True, float("inf"), 0.0)
    max_pen = 0.0

    for idx, r in enumerate(results):
        pose_ok = (not r.is_penetrating) and (
            min_clr <= 0.0 or r.signed_clearance_mm >= min_clr - 1.0e-6
        )
        if not pose_ok:
            failed_indices.append(idx)
        if r.max_penetration_mm > max_pen:
            max_pen = float(r.max_penetration_mm)
        key = (not r.is_penetrating, float(r.signed_clearance_mm), -float(r.max_penetration_mm))
        if idx == 0 or key < worst_key:
            worst_key = key
            worst_idx = idx

    worst_res = results[worst_idx]
    worst_ta = ta_arr[worst_idx]
    worst_tb = tb_arr[worst_idx] if tb_arr is not None else None
    worst_pt_a, worst_pt_b = _compute_witness_points_fp64(
        part_a,
        part_b,
        transform_a=worst_ta,
        transform_b=worst_tb,
        is_penetrating=worst_res.is_penetrating,
        max_penetration_mm=worst_res.max_penetration_mm,
    )

    n_failed = len(failed_indices)
    n_passed = n_poses - n_failed
    passed = n_failed == 0
    poses_per_sec = n_poses / max(elapsed_s, 1.0e-9)

    payload: dict[str, Any] = {
        "command": "poses",
        "part_a": part_a.name,
        "part_b": part_b.name,
        "passed": passed,
        "device": part_a.device,
        "precision": preset.name,
        "mode": mode,
        "min_clearance_required_mm": float(min_clr),
        "max_dist_mm": _json_float(max_dist_req),
        "n_poses": n_poses,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "min_clearance_mm": _json_float(worst_res.signed_clearance_mm),
        "worst_clearance_mm": _json_float(worst_res.signed_clearance_mm),
        "worst_distance_is_lower_bound": bool(
            math.isinf(worst_res.upper_bound_mm)
            or (worst_res.upper_bound_mm - worst_res.lower_bound_mm > 1.0e-6)
        ),
        "max_penetration_mm": _json_float(max_pen),
        "worst_pose_index": worst_idx,
        "worst_point_a_mm": worst_pt_a,
        "worst_point_b_mm": worst_pt_b,
        "poses_per_sec": _json_float(poses_per_sec),
        "elapsed_ms": _json_float(elapsed_ms),
        "failed_pose_indices": failed_indices[:200],
    }
    summary = (
        f"{n_poses} poses, min_clr={_fmt_float(worst_res.signed_clearance_mm)} mm "
        f"({n_failed} fails)"
    )
    return passed, payload, summary


def _run_wall_check(
    part: GpuBvhPart,
    *,
    min_wall: float = 1.5,
    samples: int = 60_000,
    max_opening_deg: float = DEFAULT_WALL_OPENING_MAX_DEG,
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> tuple[bool, dict[str, Any], str]:
    min_w = _validate_finite_float(min_wall, "--min-wall", min_val=0.0, strictly_greater=True)
    n_samp = _validate_bounded_count(
        samples, "--samples", max_count=_MAX_CLI_WALL_SAMPLES, bytes_per_item=64
    )
    max_open = _validate_finite_float(max_opening_deg, "--max-opening-deg", min_val=0.0, strictly_greater=True)
    if max_open >= 180.0:
        raise ValueError(f"--max-opening-deg must be in (0, 180), got {max_opening_deg!r}")

    res = check_wall_thickness_gpu(
        part,
        min_wall_mm=min_w,
        n_samples=n_samp,
        max_opening_deg=max_open,
        device=dev_arg,
    )
    # Fail closed if zero valid opposing-wall rays hit (guards against open-sheet / inverted pass).
    passed = bool(res.passed) and (res.n_valid_hits > 0)

    payload: dict[str, Any] = {
        "command": "wall",
        "part": part.name,
        "passed": passed,
        "device": res.device,
        "precision": preset.name,
        "min_wall_mm": _json_float(res.min_wall_mm),
        "max_opening_deg": _json_float(res.max_opening_deg),
        "thinnest_measured_mm": _json_float(res.thinnest_measured_mm),
        "p01_mm": _json_float(res.p01_mm),
        "p05_mm": _json_float(res.p05_mm),
        "median_mm": _json_float(res.median_mm),
        "n_rays": res.n_rays,
        "n_valid_hits": res.n_valid_hits,
        "n_violations": res.n_violations,
        "violation_area_frac": _json_float(res.violation_area_frac),
        "slenderness_ratio": _json_float(res.slenderness_ratio),
        "worst_point_a": _json_vec3(res.worst_point_a),
        "worst_point_b": _json_vec3(res.worst_point_b),
        "wall_ms": _json_float(res.wall_ms),
    }
    summary = f"min_wall={_fmt_float(res.thinnest_measured_mm)} mm (req {min_w:.4f} mm)"
    return passed, payload, summary


# ---------------------------------------------------------------------------
# Subcommand handlers (all 10 primitives)
# ---------------------------------------------------------------------------


def _cmd_doctor(args: argparse.Namespace, out: TextIO) -> int:
    dev_arg = _normalize_device_arg(args.device)
    active_dev = resolve_device(dev_arg)
    has_warp = warp_available()
    has_manifold = _has_manifold3d()
    step_be = _step_backend_available()
    has_nanocct = _module_available("nanocct")
    has_ocp = _module_available("OCP")
    has_mjw = _module_available("mujoco_warp")
    warp_ver: str | None = None
    cuda_avail = False
    if has_warp:
        try:
            import warp as wp

            warp_ver = str(getattr(wp, "__version__", "")) or None
            cuda_avail = bool(wp.is_cuda_available())
        except Exception:
            pass

    fp64_res = fp64_precision_self_test(device=dev_arg)
    passed = bool(fp64_res["passed"])

    payload: dict[str, Any] = {
        "command": "doctor",
        "version": __version__,
        "requested_device": args.device,
        "device": active_dev,
        "warp_available": has_warp,
        "warp_version": warp_ver,
        "cuda_available": cuda_avail,
        "manifold3d_available": has_manifold,
        "step_backend": step_be,
        "nanocct_available": has_nanocct,
        "mujoco_warp_available": has_mjw,
        "optional_deps": {
            "manifold3d": has_manifold,
            "nanocct": has_nanocct,
            "ocp": has_ocp,
            "mujoco_warp": has_mjw,
        },
        "fp64_self_test": {
            "device": fp64_res["device"],
            "exact": _json_float(fp64_res["exact"]),
            "measured": _json_float(fp64_res["measured"]),
            "abs_err": _json_float(fp64_res["abs_err"]),
            "rel_err": _json_float(fp64_res["rel_err"]),
            "passed": passed,
        },
        "passed": passed,
    }
    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        _emit_line(f"runout {__version__}", out)
        _emit_line(
            f"Device:         {active_dev} "
            f"(warp={warp_ver or 'unavailable'}, cuda={cuda_avail})",
            out,
        )
        _emit_line(
            f"Optional deps:  manifold3d={'available' if has_manifold else 'missing'}, "
            f"step={step_be or 'missing'}, "
            f"mujoco_warp={'available' if has_mjw else 'missing'}",
            out,
        )
        _emit_line(
            f"FP64 self-test: {status} "
            f"(abs_err={fp64_res['abs_err']:.2e}, rel_err={fp64_res['rel_err']:.2e})",
            out,
        )
    return 0 if passed else 1


def _cmd_info(args: argparse.Namespace, out: TextIO) -> int:
    t0 = time.perf_counter()
    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    parts_map = _load_parts_from_paths(args.paths, preset=preset, device=dev_arg)
    active_dev = next(iter(parts_map.values())).device if parts_map else resolve_device(dev_arg)

    parts_rows: list[dict[str, Any]] = []
    tot_v = 0
    tot_t = 0
    tot_vol = 0.0
    all_wt = True
    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []

    for pname, part in parts_map.items():
        nv = int(part.verts_mm.shape[0])
        nt = int(part.tris.shape[0])
        wt = bool(part.watertight)
        ed = part.edge_diagnostics
        nc = int(part.n_components)
        vol = float(part.volume_mm3)
        tot_v += nv
        tot_t += nt
        tot_vol += vol
        all_wt = all_wt and wt
        mins.append(part.aabb_min_mm)
        maxs.append(part.aabb_max_mm)
        ext = part.aabb_max_mm - part.aabb_min_mm
        parts_rows.append(
            {
                "name": pname,
                "source_path": part.metadata.get("source_path"),
                "source_format": part.metadata.get("source_format"),
                "n_vertices": nv,
                "n_triangles": nt,
                "watertight": wt,
                "open_edges": int(ed["open_edges"]),
                "nonmanifold_edges": int(ed["nonmanifold_edges"]),
                "flipped_edges": int(ed["flipped_edges"]),
                "n_components": nc,
                "volume_mm3": _json_float(vol),
                "signed_volume_mm3": _json_float(part.signed_volume_mm3),
                "surface_area_mm2": _json_float(part.surface_area_mm2),
                "aabb_min_mm": _json_vec3(part.aabb_min_mm),
                "aabb_max_mm": _json_vec3(part.aabb_max_mm),
                "extents_mm": _json_vec3(ext),
                "diag_mm": _json_float(part.diag_mm),
            }
        )

    asm_min = np.min(np.vstack(mins), axis=0) if mins else None
    asm_max = np.max(np.vstack(maxs), axis=0) if maxs else None
    wall_ms = (time.perf_counter() - t0) * 1.0e3

    payload: dict[str, Any] = {
        "command": "info",
        "device": active_dev,
        "precision": preset.name,
        "n_parts": len(parts_rows),
        "total_vertices": tot_v,
        "total_triangles": tot_t,
        "all_watertight": all_wt,
        "total_volume_mm3": _json_float(tot_vol),
        "assembly_aabb_min_mm": _json_vec3(asm_min),
        "assembly_aabb_max_mm": _json_vec3(asm_max),
        "parts": parts_rows,
        "wall_ms": _json_float(wall_ms),
    }

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        _emit_line(
            f"Parts: {len(parts_rows)} | Tris: {tot_t:,} | Verts: {tot_v:,} | "
            f"Watertight: {'yes' if all_wt else 'no'} | Device: {active_dev} | "
            f"Time: {wall_ms:.2f} ms",
            out,
        )
        if parts_rows:
            w_n = max(4, *(len(r["name"]) for r in parts_rows))
            _emit_line("", out)
            _emit_line(
                f"{'Part':<{w_n}}  {'Tris':>9}  {'Verts':>9}  {'WT':<3}  "
                f"{'Cmp':>3}  {'Volume (mm^3)':>14}  Extents (mm)",
                out,
            )
            _emit_line(
                f"{'-' * w_n}  {'-' * 9}  {'-' * 9}  {'-' * 3}  "
                f"{'-' * 3}  {'-' * 14}  {'-' * 28}",
                out,
            )
            for r in parts_rows:
                ext = r["extents_mm"] or [0.0, 0.0, 0.0]
                _emit_line(
                    f"{r['name']:<{w_n}}  {r['n_triangles']:>9,}  {r['n_vertices']:>9,}  "
                    f"{('yes' if r['watertight'] else 'no'):<3}  {r['n_components']:>3}  "
                    f"{_fmt_float(r['volume_mm3'], 3):>14}  "
                    f"{ext[0]:.3f} x {ext[1]:.3f} x {ext[2]:.3f}",
                    out,
                )
            non_wt_rows = [r for r in parts_rows if not r["watertight"]]
            if non_wt_rows:
                _emit_line("", out)
                _emit_line("Non-watertight edge diagnostics:", out)
                for r in non_wt_rows:
                    o_e = int(r["open_edges"])
                    nm_e = int(r["nonmanifold_edges"])
                    fl_e = int(r["flipped_edges"])
                    hints: list[str] = []
                    if nm_e > 0:
                        hints.append("possible unfused overlapping bodies")
                    if o_e > 0:
                        hints.append("open boundary / missing faces")
                    if fl_e > 0:
                        hints.append("inconsistent winding or duplicate faces")
                    hint_s = f" ({'; '.join(hints)})" if hints else ""
                    _emit_line(
                        f"  {r['name']}: open={o_e:,}, non-manifold={nm_e:,}, flipped={fl_e:,}{hint_s}",
                        out,
                    )
    return 0


def _cmd_check(args: argparse.Namespace, out: TextIO) -> int:
    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    if args.export_clash is not None:
        _require_manifold3d("--export-clash")
    parts_map = _load_parts_from_paths(args.paths, preset=preset, device=dev_arg)

    passed, payload, _ = _run_static_check(
        parts_map,
        min_clearance=args.min_clearance,
        max_dist=args.max_dist,
        only_failures=args.only_failures,
        top=args.top,
        all_witnesses=getattr(args, "all_witnesses", False),
        export_clash=args.export_clash,
        no_volume=args.no_volume,
        preset=preset,
        dev_arg=dev_arg,
    )

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        _emit_line(f"Status:     {status}", out)
        _emit_line(
            f"Device:     {payload['device']} | Precision: {payload['precision']} | "
            f"Parts: {payload['n_parts']} | Pairs: {payload['n_pairs_total']} "
            f"(BVH: {payload['n_pairs_bvh']}, Boolean: {payload['n_pairs_boolean']})",
            out,
        )
        _emit_line(
            f"Min clear:  {_fmt_float(payload['min_clearance_mm'])} mm "
            f"(req: {args.min_clearance:.4f} mm) | "
            f"Max overlap: {_fmt_float(payload['max_overlap_mm3'])} mm^3 | "
            f"Time: {_fmt_float(payload['wall_ms'], 2)} ms",
            out,
        )
        shown = payload["pairs"]
        if shown:
            w_a = max(6, *(len(p["part_a"]) for p in shown))
            w_b = max(6, *(len(p["part_b"]) for p in shown))
            _emit_line("", out)
            _emit_line(
                f"{'Part A':<{w_a}}  {'Part B':<{w_b}}  {'Status':<6}  "
                f"{'Clearance (mm)':>14}  {'Overlap (mm^3)':>14}  Decided By",
                out,
            )
            _emit_line(
                f"{'-' * w_a}  {'-' * w_b}  {'-' * 6}  "
                f"{'-' * 14}  {'-' * 14}  {'-' * 20}",
                out,
            )
            for p in shown:
                pst = "PASS" if p["passed"] else "FAIL"
                _emit_line(
                    f"{p['part_a']:<{w_a}}  {p['part_b']:<{w_b}}  {pst:<6}  "
                    f"{_fmt_float(p['signed_clearance_mm']):>14}  "
                    f"{_fmt_float(p['overlap_mm3']):>14}  {p['decided_by']}",
                    out,
                )
        if payload["single_component_violations"]:
            _emit_line(
                f"Single-component violations: {', '.join(payload['single_component_violations'])}",
                out,
            )
        cl = payload["clash_export"]
        if cl is not None:
            if cl.get("path") is not None:
                _emit_line(
                    f"Clash STL:  {cl['path']} "
                    f"({cl['n_pairs']} pairs, {cl['n_triangles']} tris, "
                    f"{_fmt_float(cl['volume_mm3'])} mm^3)",
                    out,
                )
            else:
                _emit_line("Clash STL:  not written (no exportable watertight clashes)", out)
            for sk in cl.get("skipped") or []:
                _emit_line(
                    f"Clash skip: {sk['part_a']} vs {sk['part_b']} ({sk['reason']})",
                    out,
                )
    return 0 if passed else 1


def _cmd_pair(args: argparse.Namespace, out: TextIO) -> int:
    min_clr = _validate_finite_float(args.min_clearance, "--min-clearance", min_val=0.0)
    max_dist_req: float | None = None
    if args.max_dist is not None:
        max_dist_req = _validate_finite_float(args.max_dist, "--max-dist", min_val=0.0)
        if min_clr > max_dist_req + 1.0e-12:
            raise ValueError(
                f"--max-dist ({max_dist_req:g}) must be >= --min-clearance ({min_clr:g})"
            )
    if args.export_clash is not None:
        _require_manifold3d("--export-clash")

    off_a = _parse_vec3(args.offset_a, "--offset-a") if args.offset_a is not None else None
    off_b = _parse_vec3(args.offset_b, "--offset-b") if args.offset_b is not None else None
    t_a_raw = _parse_transform_4x4_arg(args.transform_a, "--transform-a")
    t_b_raw = _parse_transform_4x4_arg(args.transform_b, "--transform-b")
    t_a = _compose_transform_and_offset(t_a_raw, off_a)
    t_b = _compose_transform_and_offset(t_b_raw, off_b)

    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    part_a = _load_single_part(args.file_a, preset=preset, device=dev_arg)
    part_b = _load_single_part(args.file_b, preset=preset, device=dev_arg)

    has_m3d = _has_manifold3d()
    both_watertight = bool(part_a.watertight) and bool(part_b.watertight)
    use_vol = (not args.no_volume) and has_m3d and both_watertight

    t0 = time.perf_counter()
    res = pair_distance_gpu(
        part_a,
        part_b,
        transform_a=t_a,
        transform_b=t_b,
        check_penetration=True,
        max_dist_mm=max_dist_req,
        exact=True,
        compute_overlap_volume=use_vol,
    )

    raw_ov = res.overlap_mm3 if use_vol else None
    vol_valid = (
        use_vol
        and both_watertight
        and (raw_ov is not None)
        and math.isfinite(float(raw_ov))
    )
    ov_val: float | None = float(raw_ov) if vol_valid else None

    chord_tangent = _is_chord_tangent_exempt(
        part_a,
        part_b,
        max_penetration_mm=res.max_penetration_mm,
        chord_penetration_guard=preset.chord_penetration_guard,
        transform_a=t_a,
        transform_b=t_b,
        overlap_mm3=ov_val,
        overlap_tol_mm3=OVERLAP_TOL_MM3,
        use_boolean_thickness=vol_valid,
    )
    eff_ov = 0.0 if chord_tangent else (0.0 if ov_val is None else ov_val)
    s_clr = float(res.signed_clearance_mm)

    if res.is_penetrating:
        if chord_tangent:
            pen_fail = False
            s_clr = max(0.0, s_clr)
        elif vol_valid:
            pen_fail = eff_ov > OVERLAP_TOL_MM3
            if not pen_fail and s_clr < 0.0:
                s_clr = 0.0
        else:
            pen_fail = True
            if s_clr >= 0.0 and res.max_penetration_mm > 0.0:
                s_clr = -float(res.max_penetration_mm)
    else:
        pen_fail = False

    passed = (not pen_fail) and (min_clr <= 0.0 or s_clr >= min_clr - 1.0e-6)
    dist_is_lb = bool(
        math.isinf(res.upper_bound_mm)
        or (res.upper_bound_mm - res.lower_bound_mm > 1.0e-6)
    )

    pt_a, pt_b = _compute_witness_points_fp64(
        part_a,
        part_b,
        transform_a=t_a,
        transform_b=t_b,
        is_penetrating=res.is_penetrating,
        max_penetration_mm=res.max_penetration_mm,
    )

    clash_export_info: dict[str, Any] | None = None
    if (
        args.export_clash is not None
        and (not passed)
        and (res.is_penetrating or (ov_val is not None and ov_val > 0.0))
    ):
        clash_export_info = _export_clash_stl_for_pairs(
            args.export_clash,
            [(part_a, part_b, t_a, t_b)],
        )

    wall_ms = (time.perf_counter() - t0) * 1.0e3
    payload: dict[str, Any] = {
        "command": "pair",
        "part_a": part_a.name,
        "part_b": part_b.name,
        "passed": bool(passed),
        "device": part_a.device,
        "precision": preset.name,
        "min_clearance_required_mm": float(min_clr),
        "max_dist_mm": _json_float(max_dist_req),
        "min_distance_mm": _json_float(res.min_distance_mm),
        "max_penetration_mm": _json_float(res.max_penetration_mm),
        "signed_clearance_mm": _json_float(s_clr),
        "lower_bound_mm": _json_float(res.lower_bound_mm),
        "upper_bound_mm": _json_float(res.upper_bound_mm),
        "distance_is_lower_bound": dist_is_lb,
        "is_penetrating": bool(res.is_penetrating),
        "has_strict_crossing": bool(res.has_strict_crossing),
        "is_flush_contact": bool(res.is_flush_contact),
        "overlap_mm3": _json_float(ov_val),
        "point_a_mm": pt_a,
        "point_b_mm": pt_b,
        "clash_export": clash_export_info,
        "wall_ms": _json_float(wall_ms),
    }

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        _emit_line(f"Status:     {status} ({part_a.name} vs {part_b.name}, device={part_a.device})", out)
        _emit_line(
            f"Clearance:  {_fmt_float(s_clr)} mm (req: {min_clr:.4f} mm) | "
            f"Dist: {_fmt_float(res.min_distance_mm)} mm | "
            f"Pen: {_fmt_float(res.max_penetration_mm)} mm",
            out,
        )
        if use_vol or ov_val is not None:
            _emit_line(f"Overlap:    {_fmt_float(ov_val)} mm^3", out)
        _emit_line(f"Witness A:  {_fmt_vec3(pt_a)} mm", out)
        _emit_line(f"Witness B:  {_fmt_vec3(pt_b)} mm", out)
        _emit_line(f"Time:       {wall_ms:.2f} ms", out)
        if clash_export_info is not None:
            if clash_export_info.get("path") is not None:
                _emit_line(
                    f"Clash STL:  {clash_export_info['path']} "
                    f"({clash_export_info['n_triangles']} tris, "
                    f"{_fmt_float(clash_export_info['volume_mm3'])} mm^3)",
                    out,
                )
            else:
                _emit_line("Clash STL:  not written (non-manifold/open clash pair)", out)
            for sk in clash_export_info.get("skipped") or []:
                _emit_line(
                    f"Clash skip: {sk['part_a']} vs {sk['part_b']} ({sk['reason']})",
                    out,
                )
    return 0 if passed else 1


def _cmd_swept(args: argparse.Namespace, out: TextIO) -> int:
    travel = _validate_finite_float(args.travel, "--travel", min_val=0.0, strictly_greater=True)
    min_clr = _validate_finite_float(args.min_clearance, "--min-clearance", min_val=0.0)
    res_mm: float | None = None
    if args.resolution is not None:
        res_mm = _validate_finite_float(args.resolution, "--resolution", min_val=0.0, strictly_greater=True)
    direction = _parse_dir_vec3(args.dir, "--dir")

    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    parts_map = _load_parts_from_paths(args.paths, preset=preset, device=dev_arg)

    if args.part in parts_map:
        moving: tuple[str, ...] = (args.part,)
    elif "," in args.part:
        candidates = tuple(tok.strip() for tok in args.part.split(",") if tok.strip())
        missing = [c for c in candidates if c not in parts_map]
        if not candidates or missing:
            raise ValueError(
                f"Part(s) {missing or [args.part]} not found. "
                f"Available parts: {', '.join(parts_map.keys())}"
            )
        moving = candidates
    else:
        raise ValueError(
            f"Part {args.part!r} not found. Available parts: {', '.join(parts_map.keys())}"
        )

    try:
        res = check_removable_gpu(
            parts_map,
            moving,
            direction,
            travel_mm=travel,
            min_clearance_mm=min_clr,
            sliding_step_mm=res_mm,
            chord_penetration_guard=preset.chord_penetration_guard,
            device=dev_arg,
        )
    except ModuleNotFoundError as exc:
        if "manifold3d" in str(exc).lower():
            raise ImportError(
                "Final-position overlap check in swept requires optional dependency `manifold3d`. "
                'Install with: pip install "runout[boolean]"'
            ) from exc
        raise

    if res.status == "checker_error":
        raise ValueError(res.note or "Swept disassembly check error")

    payload: dict[str, Any] = {
        "command": "swept",
        "passed": bool(res.passed),
        "status": res.status,
        "reason": res.reason,
        "moving": list(res.moving),
        "placed": list(res.placed),
        "outward": [float(x) for x in res.outward],
        "blocked_by": res.blocked_by,
        "failure_t_mm": _json_float(res.failure_t_mm),
        "min_gap_mm": _json_float(res.min_gap_mm),
        "min_clearance_required_mm": float(min_clr),
        "resolution_mm": _json_float(res_mm),
        "certified_travel_mm": _json_float(res.certified_travel_mm),
        "n_evals": res.n_evals,
        "gpu_evals": res.gpu_evals,
        "wall_ms": _json_float(res.wall_ms),
        "note": res.note,
        "device": parts_map[moving[0]].device,
        "precision": preset.name,
    }

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if res.passed else f"FAIL ({res.reason or res.status})"
        dir_str = f"({res.outward[0]:.4f}, {res.outward[1]:.4f}, {res.outward[2]:.4f})"
        _emit_line(f"Status:     {status}", out)
        _emit_line(f"Part(s):    {', '.join(res.moving)} | Dir: {dir_str} | Travel: {travel:g} mm", out)
        if res.blocked_by is not None:
            _emit_line(
                f"Blocked by: {res.blocked_by} (failure_t={_fmt_float(res.failure_t_mm)} mm)",
                out,
            )
        else:
            _emit_line("Blocked by: none", out)
        _emit_line(
            f"Min gap:    {_fmt_float(res.min_gap_mm)} mm | "
            f"Evals: {res.n_evals} | Time: {res.wall_ms:.2f} ms",
            out,
        )
        if res.note:
            _emit_line(f"Note:       {res.note}", out)
    return 0 if res.passed else 1


def _cmd_sequence(args: argparse.Namespace, out: TextIO) -> int:
    if bool(args.manifest) == bool(args.init_manifest):
        raise ValueError("Specify exactly one of --manifest <build.json> or --init-manifest <out.json>")

    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    travel = _validate_finite_float(args.travel, "--travel", min_val=0.0, strictly_greater=True)

    parts_map = _load_parts_from_paths(args.paths, preset=preset, device=dev_arg)
    active_dev = next(iter(parts_map.values())).device if parts_map else resolve_device(dev_arg)

    if args.init_manifest:
        raw_dir = args.dir if args.dir is not None else "0,0,1"
        dir_vec = _parse_dir_vec3(raw_dir, "--dir")
        u = np.asarray(dir_vec, dtype=np.float64)
        u = u / float(np.linalg.norm(u))
        min_clr = _validate_finite_float(
            0.0 if args.min_clearance is None else args.min_clearance,
            "--min-clearance",
            min_val=0.0,
        )
        # Order parts by ascending projection along outward withdrawal direction
        # so the lowest part acts as the stationary base and subsequent parts stack outward.
        ordered = sorted(
            parts_map.keys(),
            key=lambda n: (float(parts_map[n].origin_mm @ u), n),
        )
        base_parts = [ordered[0]] if len(ordered) >= 2 else []
        step_parts = ordered[1:] if len(ordered) >= 2 else ordered
        scaffold = {
            "schema_version": 1,
            "base": base_parts,
            "min_clearance_mm": float(min_clr),
            "welds": [],
            "steps": [
                {
                    "id": f"{idx + 1:03d}",
                    "parts": [pname],
                    "outward": [float(u[0]), float(u[1]), float(u[2])],
                    "travel_mm": float(travel),
                }
                for idx, pname in enumerate(step_parts)
            ],
        }
        out_path = Path(args.init_manifest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(scaffold, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        payload_init: dict[str, Any] = {
            "command": "sequence",
            "action": "init_manifest",
            "passed": True,
            "manifest": str(out_path),
            "device": active_dev,
            "precision": preset.name,
            "n_parts": len(parts_map),
            "base": base_parts,
            "n_steps": len(scaffold["steps"]),
            "outward": [float(u[0]), float(u[1]), float(u[2])],
            "travel_mm": float(travel),
        }
        if args.json:
            _emit_json(payload_init, out)
        elif not args.quiet:
            _emit_line(
                f"Wrote sequence manifest: {out_path} "
                f"({len(scaffold['steps'])} steps, base={', '.join(base_parts) or 'none'})",
                out,
            )
        return 0

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sequence manifest not found: {manifest_path}")
    try:
        raw_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in sequence manifest {manifest_path}: {exc}") from exc

    welds: list[tuple[str, str]] | None = None
    manifest_min_clr = 0.0
    manifest_stop = False
    if isinstance(raw_doc, list):
        raw_steps = raw_doc
    elif isinstance(raw_doc, dict):
        if "steps" not in raw_doc or not isinstance(raw_doc["steps"], list):
            raise ValueError(f"Sequence manifest {manifest_path} must contain a 'steps' list")
        raw_steps = raw_doc["steps"]
        m_clr = _get_manifest_float(raw_doc, "min_clearance_mm", 0.0, "manifest", min_val=0.0)
        assert m_clr is not None
        manifest_min_clr = m_clr
        manifest_stop = _get_manifest_bool(raw_doc, "stop_on_first_failure", False, "manifest")
        if "welds" in raw_doc:
            welds = _validate_manifest_pair_list(raw_doc["welds"], "manifest.welds")
    else:
        raise ValueError(f"Sequence manifest {manifest_path} must be a JSON object or list of steps")

    eff_min_clr = manifest_min_clr if args.min_clearance is None else float(args.min_clearance)
    eff_stop = bool(args.stop_on_first_failure or manifest_stop)

    passed, payload, _ = _run_sequence_check(
        parts_map,
        raw_steps=raw_steps,
        min_clearance=eff_min_clr,
        default_travel=travel,
        welds=welds,
        stop_on_first_failure=eff_stop,
        manifest_label=str(manifest_path),
        preset=preset,
        dev_arg=dev_arg,
    )

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        _emit_line(
            f"Status:     {status} ({payload['n_passed']}/{payload['n_steps']} steps passed, "
            f"device={payload['device']})",
            out,
        )
        _emit_line(
            f"Min gap:    {_fmt_float(payload['min_gap_mm'])} mm | "
            f"Evals: {payload['n_evals']} | Time: {_fmt_float(payload['wall_ms'], 2)} ms",
            out,
        )
        steps_out = payload["steps"]
        if steps_out:
            w_p = max(5, *(len(",".join(s["moving"])) for s in steps_out))
            _emit_line("", out)
            _emit_line(
                f"{'Step':<5}  {'Parts':<{w_p}}  {'Status':<6}  "
                f"{'Min Gap (mm)':>12}  {'Blocked By':<16}  Fail t (mm)",
                out,
            )
            _emit_line(
                f"{'-' * 5}  {'-' * w_p}  {'-' * 6}  "
                f"{'-' * 12}  {'-' * 16}  {'-' * 11}",
                out,
            )
            for s in steps_out:
                st = "PASS" if s["passed"] else "FAIL"
                _emit_line(
                    f"{str(s['step_id'] or s['step']):<5}  {','.join(s['moving']):<{w_p}}  "
                    f"{st:<6}  {_fmt_float(s['min_gap_mm']):>12}  "
                    f"{(s['blocked_by'] or 'none'):<16}  {_fmt_float(s['failure_t_mm'])}",
                    out,
                )
            noted_steps = [s for s in steps_out if s["passed"] and s.get("note")]
            if noted_steps:
                _emit_line("", out)
                _emit_line("Notes:", out)
                for s in noted_steps:
                    _emit_line(f"  step {s['step_id'] or s['step']}: {s['note']}", out)
    return 0 if passed else 1


def _cmd_poses(args: argparse.Namespace, out: TextIO) -> int:
    has_file = args.transforms is not None
    has_rot = (args.rotate_axis is not None) or (args.angles is not None)
    has_trans = (args.translate is not None) or (args.steps is not None)

    n_modes = int(has_file) + int(has_rot) + int(has_trans)
    if n_modes == 0:
        raise ValueError(
            "Specify one pose source: --transforms <path>, "
            "--rotate-axis <x|y|z> --angles <start,end,count>, or "
            "--translate <dx,dy,dz> --steps <N>"
        )
    if n_modes > 1:
        raise ValueError(
            "--transforms, --rotate-axis/--angles, and --translate/--steps are mutually exclusive"
        )
    if args.transforms_b is not None and not has_file:
        raise ValueError("--transforms-b can only be used together with --transforms")

    transforms_b: np.ndarray | None = None
    if has_file:
        mode = "transforms"
        transforms_a = _load_array_from_file(
            Path(args.transforms),
            ("transforms_a", "transforms", "T_a", "matrices", "arr_0"),
        )
        if args.transforms_b is not None:
            transforms_b = _load_array_from_file(
                Path(args.transforms_b),
                ("transforms_b", "T_b", "transforms", "matrices", "arr_0"),
            )
    elif has_rot:
        if args.rotate_axis is None or args.angles is None:
            raise ValueError("Rotation sweep requires both --rotate-axis and --angles")
        mode = "rotate"
        axis_unit = _parse_axis_vec3(args.rotate_axis, "--rotate-axis")
        angles_deg = _parse_angles_spec(args.angles)
        pivot = _parse_vec3(args.pivot, "--pivot") if args.pivot is not None else (0.0, 0.0, 0.0)
        transforms_a = _build_rotation_sweep_transforms(axis_unit, angles_deg, pivot)
    else:
        if args.translate is None or args.steps is None:
            raise ValueError("Translation sweep requires both --translate dx,dy,dz and --steps N")
        mode = "translate"
        delta = _parse_vec3(args.translate, "--translate")
        transforms_a = _build_translation_sweep_transforms(delta, int(args.steps))

    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    part_a = _load_single_part(args.file_a, preset=preset, device=dev_arg)
    part_b = _load_single_part(args.file_b, preset=preset, device=dev_arg)

    passed, payload, _ = _run_poses_check(
        part_a,
        part_b,
        transforms_a=transforms_a,
        transforms_b=transforms_b,
        mode=mode,
        min_clearance=args.min_clearance,
        max_dist=args.max_dist,
        preset=preset,
    )

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        _emit_line(
            f"Status:     {status} ({part_a.name} vs {part_b.name}, "
            f"{payload['n_passed']}/{payload['n_poses']} poses passed, device={payload['device']})",
            out,
        )
        _emit_line(
            f"Min clear:  {_fmt_float(payload['worst_clearance_mm'])} mm "
            f"(req: {args.min_clearance:.4f} mm) at pose #{payload['worst_pose_index']}",
            out,
        )
        _emit_line(f"Witness A:  {_fmt_vec3(payload['worst_point_a_mm'])} mm", out)
        _emit_line(f"Witness B:  {_fmt_vec3(payload['worst_point_b_mm'])} mm", out)
        _emit_line(
            f"Rate:       {_fmt_float(payload['poses_per_sec'], 1)} poses/s | "
            f"Time: {_fmt_float(payload['elapsed_ms'], 2)} ms",
            out,
        )
    return 0 if passed else 1


def _cmd_wall(args: argparse.Namespace, out: TextIO) -> int:
    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    part = _load_single_part(args.file, preset=preset, device=dev_arg)

    passed, payload, _ = _run_wall_check(
        part,
        min_wall=args.min_wall,
        samples=args.samples,
        max_opening_deg=args.max_opening_deg,
        preset=preset,
        dev_arg=dev_arg,
    )

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        status = "PASS" if passed else "FAIL"
        _emit_line(f"Status:     {status} (part={part.name}, device={payload['device']})", out)
        _emit_line(
            f"Min wall:   {_fmt_float(payload['thinnest_measured_mm'])} mm "
            f"(req: {args.min_wall:.4f} mm)",
            out,
        )
        _emit_line(
            f"p05 / med:  {_fmt_float(payload['p05_mm'])} mm / {_fmt_float(payload['median_mm'])} mm",
            out,
        )
        vfrac = payload["violation_area_frac"] or 0.0
        _emit_line(
            f"Violations: {payload['n_violations']} / {payload['n_valid_hits']} valid hits "
            f"(area frac: {vfrac * 100.0:.2f}%)",
            out,
        )
        _emit_line(f"Time:       {_fmt_float(payload['wall_ms'], 2)} ms", out)
    return 0 if passed else 1


def _resolve_manifest_path(base_dir: Path, raw_path: str | Path) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _load_manifest_parts(
    spec: Any,
    base_dir: Path,
    *,
    preset: PrecisionPreset,
    dev_arg: str | None,
) -> dict[str, GpuBvhPart]:
    if spec is None:
        return {}
    if isinstance(spec, str):
        if not spec.strip():
            raise ValueError("Manifest 'parts'/'paths' string must be non-empty")
        return _load_parts_from_paths(
            [_resolve_manifest_path(base_dir, spec)],
            preset=preset,
            device=dev_arg,
        )
    if isinstance(spec, Mapping):
        parts: dict[str, GpuBvhPart] = {}
        for pname, raw_p in spec.items():
            if not isinstance(pname, str) or not pname.strip():
                raise ValueError(f"Manifest parts key must be a non-empty string, got {pname!r}")
            if not isinstance(raw_p, str) or not raw_p.strip():
                raise ValueError(f"Manifest parts[{pname!r}] path must be a non-empty string, got {raw_p!r}")
            fp = _resolve_manifest_path(base_dir, raw_p)
            parts[pname] = _load_single_part(fp, name=pname, preset=preset, device=dev_arg)
        return parts
    if isinstance(spec, list):
        resolved: list[Path] = []
        for idx, item in enumerate(spec):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Manifest parts[{idx}] must be a non-empty path string, got {item!r}")
            resolved.append(_resolve_manifest_path(base_dir, item))
        return _load_parts_from_paths(resolved, preset=preset, device=dev_arg)
    raise ValueError(f"Unsupported 'parts'/'paths' specification in manifest: {type(spec).__name__}")


def _cmd_verify(args: argparse.Namespace, out: TextIO) -> int:
    t_suite = time.perf_counter()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Verify manifest not found: {manifest_path}")
    base_dir = manifest_path.resolve().parent

    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in verify manifest {manifest_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("Verify manifest root must be a JSON object")

    raw_gates = doc.get("gates")
    if not isinstance(raw_gates, list) or not raw_gates:
        raise ValueError("Verify manifest must contain a non-empty 'gates' list")

    raw_suite_name = _get_manifest_str(doc, "name", None, "manifest", allow_none=True, non_empty=False)
    if not raw_suite_name:
        raw_suite_name = _get_manifest_str(doc, "suite", None, "manifest", allow_none=True, non_empty=False)
    suite_name = raw_suite_name or manifest_path.stem

    if args.precision is not None:
        eff_precision_name: str = args.precision
    else:
        p_doc = _get_manifest_str(doc, "precision", "standard", "manifest")
        assert p_doc is not None
        eff_precision_name = p_doc
    preset = _resolve_cli_precision(eff_precision_name)

    if args.device != "auto":
        raw_dev: str = args.device
    else:
        d_doc = _get_manifest_str(doc, "device", "auto", "manifest")
        assert d_doc is not None
        raw_dev = d_doc
    dev_arg = _normalize_device_arg(raw_dev)

    suite_parts_spec = doc.get("parts", doc.get("paths"))
    suite_parts = _load_manifest_parts(suite_parts_spec, base_dir, preset=preset, dev_arg=dev_arg)
    active_dev = next(iter(suite_parts.values())).device if suite_parts else resolve_device(dev_arg)

    gate_reports: list[dict[str, Any]] = []
    n_passed = 0
    n_failed = 0
    n_skipped = 0
    halted = False

    for idx, gate in enumerate(raw_gates):
        g_ctx = f"gates[{idx}]"
        if not isinstance(gate, dict):
            raise ValueError(f"Gate #{idx + 1} in verify manifest must be a JSON object")
        raw_g_type = _get_manifest_str(gate, "type", "", g_ctx, non_empty=False)
        assert raw_g_type is not None
        g_type = raw_g_type.strip().lower()
        if g_type not in ("static", "sequence", "poses", "wall"):
            raise ValueError(
                f"Gate #{idx + 1} has unsupported type {g_type!r}; "
                "expected one of: static, sequence, poses, wall"
            )
        raw_g_name = _get_manifest_str(gate, "name", None, g_ctx, allow_none=True, non_empty=False)
        g_name = raw_g_name or f"{g_type}_{idx + 1}"
        g_ctx = f"gate[{g_name}]"
        enabled = _get_manifest_bool(gate, "enabled", True, g_ctx)

        if not enabled:
            n_skipped += 1
            gate_reports.append(
                {
                    "name": g_name,
                    "type": g_type,
                    "status": "skipped",
                    "passed": None,
                    "elapsed_ms": 0.0,
                    "summary": "disabled",
                    "result": None,
                }
            )
            continue

        if halted:
            n_skipped += 1
            gate_reports.append(
                {
                    "name": g_name,
                    "type": g_type,
                    "status": "skipped",
                    "passed": None,
                    "elapsed_ms": 0.0,
                    "summary": "skipped (--fail-fast)",
                    "result": None,
                }
            )
            continue

        tg0 = time.perf_counter()
        g_parts_spec = gate.get("parts", gate.get("paths"))
        g_parts = (
            _load_manifest_parts(g_parts_spec, base_dir, preset=preset, dev_arg=dev_arg)
            if g_parts_spec is not None
            else suite_parts
        )

        if g_type == "static":
            if not g_parts:
                raise ValueError(f"Gate {g_name!r} (static) requires suite or gate 'parts'/'paths'")
            exp_raw = _get_manifest_str(gate, "export_clash", None, g_ctx, allow_none=True)
            exp_path = _resolve_manifest_path(base_dir, exp_raw) if exp_raw else None
            skip_p = (
                _validate_manifest_pair_list(gate["skip_pairs"], f"{g_ctx}.skip_pairs")
                if "skip_pairs" in gate
                else []
            )
            st_min_clr = _get_manifest_float(gate, "min_clearance_mm", 0.0, g_ctx, min_val=0.0)
            assert st_min_clr is not None
            st_max_dist = _get_manifest_float(
                gate, "max_dist_mm", None, g_ctx, allow_none=True, min_val=0.0
            )
            st_top = _get_manifest_int(gate, "top", None, g_ctx, allow_none=True, min_val=1)
            g_ok, g_res, g_sum = _run_static_check(
                g_parts,
                min_clearance=st_min_clr,
                max_dist=st_max_dist,
                only_failures=_get_manifest_bool(gate, "only_failures", False, g_ctx),
                top=st_top,
                export_clash=exp_path,
                no_volume=_get_manifest_bool(gate, "no_volume", False, g_ctx),
                skip_pairs=skip_p,
                preset=preset,
                dev_arg=dev_arg,
            )

        elif g_type == "sequence":
            if not g_parts:
                raise ValueError(f"Gate {g_name!r} (sequence) requires suite or gate 'parts'/'paths'")
            seq_manifest = _get_manifest_str(gate, "manifest", None, g_ctx, allow_none=True)
            welds = (
                _validate_manifest_pair_list(gate["welds"], f"{g_ctx}.welds")
                if "welds" in gate
                else None
            )
            seq_min_clr = _get_manifest_float(gate, "min_clearance_mm", 0.0, g_ctx, min_val=0.0)
            assert seq_min_clr is not None
            seq_stop = _get_manifest_bool(gate, "stop_on_first_failure", False, g_ctx)
            seq_travel = _get_manifest_float(
                gate, "travel_mm", 200.0, g_ctx, min_val=0.0, strictly_greater=True
            )
            assert seq_travel is not None
            if seq_manifest:
                sm_path = _resolve_manifest_path(base_dir, seq_manifest)
                if not sm_path.is_file():
                    raise FileNotFoundError(f"Gate {g_name!r} sequence manifest not found: {sm_path}")
                try:
                    sm_doc = json.loads(sm_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in gate {g_name!r} manifest {sm_path}: {exc}") from exc
                if isinstance(sm_doc, list):
                    raw_steps = sm_doc
                elif isinstance(sm_doc, dict) and isinstance(sm_doc.get("steps"), list):
                    raw_steps = sm_doc["steps"]
                    if "min_clearance_mm" not in gate and "min_clearance_mm" in sm_doc:
                        sm_clr = _get_manifest_float(
                            sm_doc, "min_clearance_mm", 0.0, f"{g_ctx}.manifest", min_val=0.0
                        )
                        assert sm_clr is not None
                        seq_min_clr = sm_clr
                    if welds is None and "welds" in sm_doc:
                        welds = _validate_manifest_pair_list(sm_doc["welds"], f"{g_ctx}.manifest.welds")
                else:
                    raise ValueError(f"Invalid sequence manifest format in {sm_path}")
                seq_label: str | None = str(sm_path)
            else:
                raw_steps = gate.get("steps")
                if not isinstance(raw_steps, list):
                    raise ValueError(f"Gate {g_name!r} (sequence) requires 'steps' list or 'manifest'")
                seq_label = None
            g_ok, g_res, g_sum = _run_sequence_check(
                g_parts,
                raw_steps=raw_steps,
                min_clearance=seq_min_clr,
                default_travel=seq_travel,
                welds=welds,
                stop_on_first_failure=seq_stop,
                manifest_label=seq_label,
                preset=preset,
                dev_arg=dev_arg,
            )

        elif g_type == "poses":
            if "file_a" in gate:
                fa_s = _get_manifest_str(gate, "file_a", None, g_ctx)
                assert fa_s is not None
                pa = _load_single_part(
                    _resolve_manifest_path(base_dir, fa_s),
                    preset=preset,
                    device=dev_arg,
                )
            elif "part_a" in gate:
                pname_a = _get_manifest_str(gate, "part_a", None, g_ctx)
                assert pname_a is not None
                if pname_a not in g_parts:
                    raise ValueError(f"Gate {g_name!r} part_a {pname_a!r} not found in loaded parts")
                pa = g_parts[pname_a]
            else:
                raise ValueError(f"Gate {g_name!r} (poses) requires 'part_a' or 'file_a'")

            if "file_b" in gate:
                fb_s = _get_manifest_str(gate, "file_b", None, g_ctx)
                assert fb_s is not None
                pb = _load_single_part(
                    _resolve_manifest_path(base_dir, fb_s),
                    preset=preset,
                    device=dev_arg,
                )
            elif "part_b" in gate:
                pname_b = _get_manifest_str(gate, "part_b", None, g_ctx)
                assert pname_b is not None
                if pname_b not in g_parts:
                    raise ValueError(f"Gate {g_name!r} part_b {pname_b!r} not found in loaded parts")
                pb = g_parts[pname_b]
            else:
                raise ValueError(f"Gate {g_name!r} (poses) requires 'part_b' or 'file_b'")

            tb_arr: np.ndarray | None = None
            if "transforms" in gate and gate["transforms"] is not None:
                p_mode = "transforms"
                t_raw = gate["transforms"]
                if isinstance(t_raw, str):
                    ta_arr = _load_array_from_file(
                        _resolve_manifest_path(base_dir, t_raw),
                        ("transforms_a", "transforms", "T_a", "matrices", "arr_0"),
                    )
                else:
                    ta_arr = _validate_rigid_batch(t_raw, f"{g_ctx}.transforms")
                if "transforms_b" in gate and gate["transforms_b"] is not None:
                    tb_raw = gate["transforms_b"]
                    if isinstance(tb_raw, str):
                        tb_arr = _load_array_from_file(
                            _resolve_manifest_path(base_dir, tb_raw),
                            ("transforms_b", "T_b", "transforms", "matrices", "arr_0"),
                        )
                    else:
                        tb_arr = _validate_rigid_batch(tb_raw, f"{g_ctx}.transforms_b")
            elif "rotate_axis" in gate or "angles" in gate:
                if "rotate_axis" not in gate or "angles" not in gate:
                    raise ValueError(f"Gate {g_name!r} (poses) requires both 'rotate_axis' and 'angles'")
                p_mode = "rotate"
                ax_u = _parse_axis_vec3(gate["rotate_axis"], f"{g_ctx}.rotate_axis")
                ang_deg = _parse_angles_spec(gate["angles"])
                piv = _parse_vec3(gate["pivot"], f"{g_ctx}.pivot") if gate.get("pivot") is not None else (0.0, 0.0, 0.0)
                ta_arr = _build_rotation_sweep_transforms(ax_u, ang_deg, piv)
            elif "translate" in gate:
                p_mode = "translate"
                delta = _parse_vec3(gate["translate"], f"{g_ctx}.translate")
                if "steps" not in gate:
                    raise ValueError(f"Gate {g_name!r} (poses) with 'translate' requires 'steps'")
                p_steps = _get_manifest_int(gate, "steps", None, g_ctx, min_val=1)
                assert p_steps is not None
                ta_arr = _build_translation_sweep_transforms(delta, p_steps)
            else:
                raise ValueError(
                    f"Gate {g_name!r} (poses) requires 'transforms', 'rotate_axis'+'angles', or 'translate'+'steps'"
                )

            pos_min_clr = _get_manifest_float(gate, "min_clearance_mm", 0.0, g_ctx, min_val=0.0)
            assert pos_min_clr is not None
            pos_max_dist = _get_manifest_float(
                gate, "max_dist_mm", None, g_ctx, allow_none=True, min_val=0.0
            )
            g_ok, g_res, g_sum = _run_poses_check(
                pa,
                pb,
                transforms_a=ta_arr,
                transforms_b=tb_arr,
                mode=p_mode,
                min_clearance=pos_min_clr,
                max_dist=pos_max_dist,
                preset=preset,
            )

        else:  # wall
            if "file" in gate:
                wf_s = _get_manifest_str(gate, "file", None, g_ctx)
                assert wf_s is not None
                w_part = _load_single_part(
                    _resolve_manifest_path(base_dir, wf_s),
                    preset=preset,
                    device=dev_arg,
                )
            elif "part" in gate:
                w_name = _get_manifest_str(gate, "part", None, g_ctx)
                assert w_name is not None
                if w_name not in g_parts:
                    raise ValueError(f"Gate {g_name!r} part {w_name!r} not found in loaded parts")
                w_part = g_parts[w_name]
            else:
                raise ValueError(f"Gate {g_name!r} (wall) requires 'part' or 'file'")
            w_min = _get_manifest_float(
                gate, "min_wall_mm", 1.5, g_ctx, min_val=0.0, strictly_greater=True
            )
            w_samp = _get_manifest_int(gate, "samples", 60_000, g_ctx, min_val=1)
            w_open = _get_manifest_float(
                gate,
                "max_opening_deg",
                DEFAULT_WALL_OPENING_MAX_DEG,
                g_ctx,
                min_val=0.0,
                strictly_greater=True,
            )
            assert w_min is not None and w_samp is not None and w_open is not None
            g_ok, g_res, g_sum = _run_wall_check(
                w_part,
                min_wall=w_min,
                samples=w_samp,
                max_opening_deg=w_open,
                preset=preset,
                dev_arg=dev_arg,
            )

        g_ms = (time.perf_counter() - tg0) * 1.0e3
        if g_ok:
            n_passed += 1
        else:
            n_failed += 1
            if args.fail_fast:
                halted = True

        gate_reports.append(
            {
                "name": g_name,
                "type": g_type,
                "status": "pass" if g_ok else "fail",
                "passed": bool(g_ok),
                "elapsed_ms": _json_float(g_ms),
                "summary": g_sum,
                "result": g_res,
            }
        )

    suite_ms = (time.perf_counter() - t_suite) * 1.0e3
    suite_passed = n_failed == 0
    n_enabled_ran = n_passed + n_failed

    payload: dict[str, Any] = {
        "command": "verify",
        "suite": suite_name,
        "manifest": str(manifest_path),
        "passed": suite_passed,
        "device": active_dev,
        "precision": preset.name,
        "fail_fast": bool(args.fail_fast),
        "n_gates": len(gate_reports),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_skipped": n_skipped,
        "elapsed_ms": _json_float(suite_ms),
        "gates": gate_reports,
    }

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        st_str = "PASS" if suite_passed else "FAIL"
        _emit_line(f"Suite:  {suite_name} (device={active_dev}, precision={preset.name})", out)
        _emit_line(
            f"Status: {st_str} ({n_passed}/{n_enabled_ran} gates passed, "
            f"{n_failed} failed, {n_skipped} skipped) | Time: {suite_ms:.2f} ms",
            out,
        )
        _emit_line("", out)
        w_g = max(4, *(len(g["name"]) for g in gate_reports))
        _emit_line(f"{'Gate':<{w_g}}  {'Type':<8}  {'Status':<6}  {'Time (ms)':>9}  Summary", out)
        _emit_line(f"{'-' * w_g}  {'-' * 8}  {'-' * 6}  {'-' * 9}  {'-' * 36}", out)
        for g in gate_reports:
            st = "PASS" if g["status"] == "pass" else ("FAIL" if g["status"] == "fail" else "SKIP")
            _emit_line(
                f"{g['name']:<{w_g}}  {g['type']:<8}  {st:<6}  "
                f"{_fmt_float(g['elapsed_ms'], 2):>9}  {g['summary']}",
                out,
            )
    return 0 if suite_passed else 1


def _cmd_convert(args: argparse.Namespace, out: TextIO) -> int:
    t0 = time.perf_counter()
    in_path = Path(args.input)
    out_path = Path(args.output)
    if out_path.suffix.lower() != ".stl":
        raise ValueError(f"Output path must end with .stl, got {out_path!r}")

    dev_arg = _normalize_device_arg(args.device)
    preset = _resolve_cli_precision(args.precision)
    part = _load_single_part(in_path, preset=preset, device=dev_arg)

    written = write_binary_stl(
        out_path,
        part.verts_mm,
        part.tris,
        header=f"runout convert {part.name} ({preset.name})",
    )
    out_bytes = int(written.stat().st_size)
    wall_ms = (time.perf_counter() - t0) * 1.0e3

    payload: dict[str, Any] = {
        "command": "convert",
        "input": str(in_path),
        "output": str(written),
        "part": part.name,
        "source_format": part.metadata.get("source_format") or in_path.suffix.lstrip(".").lower(),
        "device": part.device,
        "precision": preset.name,
        "n_vertices": int(part.verts_mm.shape[0]),
        "n_triangles": int(part.tris.shape[0]),
        "watertight": bool(part.watertight),
        "volume_mm3": _json_float(part.volume_mm3),
        "output_bytes": out_bytes,
        "wall_ms": _json_float(wall_ms),
    }

    if args.json:
        _emit_json(payload, out)
    elif not args.quiet:
        _emit_line(f"Converted:  {in_path} -> {written}", out)
        _emit_line(
            f"Mesh:       {payload['n_triangles']:,} tris, {payload['n_vertices']:,} verts | "
            f"Watertight: {'yes' if payload['watertight'] else 'no'} | "
            f"Volume: {_fmt_float(payload['volume_mm3'], 3)} mm^3",
            out,
        )
        _emit_line(f"Output:     {out_bytes:,} bytes | Time: {wall_ms:.2f} ms", out)
    return 0


# ---------------------------------------------------------------------------
# Argument parser & main entry point
# ---------------------------------------------------------------------------


def _add_common_output_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto, cuda:0, cpu, or numpy (default: auto).",
    )
    p.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON output.")
    p.add_argument("-q", "--quiet", action="store_true", help="Suppress human-readable stdout.")


def _add_precision_flag(p: argparse.ArgumentParser, *, default: str | None = "standard") -> None:
    p.add_argument(
        "--precision",
        choices=_precision_choices(),
        default=default,
        help="Precision preset: draft, standard, fine, metrology (plus legacy strict, press_fit).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="runout",
        description="FP64-exact GPU/CPU CAD assembly clearance, swept disassembly, kinematics, and wall-thickness CLI.",
    )
    parser.add_argument("--version", "-V", action="version", version=f"runout {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. doctor
    p_doc = sub.add_parser("doctor", help="Probe runtime device, optional backends, and FP64 self-test.")
    _add_common_output_flags(p_doc)
    p_doc.set_defaults(handler=_cmd_doctor)

    # 2. info
    p_info = sub.add_parser("info", help="Print per-part triangle counts, watertightness, volume, and AABB.")
    p_info.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    _add_precision_flag(p_info)
    _add_common_output_flags(p_info)
    p_info.set_defaults(handler=_cmd_info)

    # 3. check
    p_chk = sub.add_parser("check", help="Check static multi-part assembly clearances and overlaps.")
    p_chk.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    p_chk.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance in mm (default: 0.0).")
    p_chk.add_argument("--max-dist", type=float, default=None, help="Optional maximum distance cutoff in mm.")
    p_chk.add_argument("--only-failures", action="store_true", help="Show/return only failing pairs.")
    p_chk.add_argument("--top", type=int, default=None, metavar="N", help="Show/return only the N tightest pairs.")
    p_chk.add_argument("--all-witnesses", action="store_true", help="Compute FP64 witness points for all emitted pairs (default: failures + 10 closest).")
    p_chk.add_argument("--export-clash", default=None, metavar="PATH", help="Export merged 3D binary STL of colliding pairs.")
    p_chk.add_argument("--no-volume", action="store_true", help="Skip manifold3d boolean overlap volume escalation.")
    _add_precision_flag(p_chk)
    _add_common_output_flags(p_chk)
    p_chk.set_defaults(handler=_cmd_check)

    # 4. pair
    p_pair = sub.add_parser("pair", help="Exact single-pair distance, penetration, and witness points.")
    p_pair.add_argument("file_a", help="Path to first .step/.stp/.stl/.obj part.")
    p_pair.add_argument("file_b", help="Path to second .step/.stp/.stl/.obj part.")
    p_pair.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance in mm (default: 0.0).")
    p_pair.add_argument("--max-dist", type=float, default=None, help="Optional maximum distance cutoff in mm.")
    p_pair.add_argument("--offset-a", default=None, metavar="DX,DY,DZ", help="Translation offset for file_a in mm.")
    p_pair.add_argument("--offset-b", default=None, metavar="DX,DY,DZ", help="Translation offset for file_b in mm.")
    p_pair.add_argument("--transform-a", default=None, metavar="PATH_OR_JSON", help="4x4 rigid SE(3) transform for file_a.")
    p_pair.add_argument("--transform-b", default=None, metavar="PATH_OR_JSON", help="4x4 rigid SE(3) transform for file_b.")
    p_pair.add_argument("--export-clash", default=None, metavar="PATH", help="Export 3D binary STL clash solid if colliding.")
    p_pair.add_argument("--no-volume", action="store_true", help="Skip manifold3d boolean overlap volume escalation.")
    _add_precision_flag(p_pair)
    _add_common_output_flags(p_pair)
    p_pair.set_defaults(handler=_cmd_pair)

    # 5. swept
    p_sw = sub.add_parser("swept", help="Verify continuous zero-tunneling linear withdrawal of a part.")
    p_sw.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    p_sw.add_argument("--part", required=True, help="Moving part name (or comma-separated names) to withdraw.")
    p_sw.add_argument("--dir", required=True, metavar="DX,DY,DZ", help="Outward withdrawal direction vector as dx,dy,dz.")
    p_sw.add_argument("--travel", type=float, default=200.0, help="Minimum withdrawal travel distance in mm (default: 200.0).")
    p_sw.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance along path in mm (default: 0.0).")
    p_sw.add_argument("--resolution", type=float, default=None, help="Optional sweep/sliding step resolution in mm.")
    _add_precision_flag(p_sw)
    _add_common_output_flags(p_sw)
    p_sw.set_defaults(handler=_cmd_swept)

    # 6. sequence
    p_seq = sub.add_parser("sequence", help="Verify multi-step assembly build order or scaffold a manifest.")
    p_seq.add_argument("paths", nargs="+", help="One or more .step/.stp/.stl/.obj files or directories.")
    p_seq.add_argument("--manifest", default=None, metavar="BUILD_JSON", help="Path to sequence manifest JSON.")
    p_seq.add_argument("--init-manifest", default=None, metavar="OUT_JSON", help="Write a starter sequence manifest JSON.")
    p_seq.add_argument("--dir", default=None, metavar="DX,DY,DZ", help="Default outward direction for --init-manifest (default: 0,0,1).")
    p_seq.add_argument("--travel", type=float, default=200.0, help="Default travel distance in mm (default: 200.0).")
    p_seq.add_argument("--min-clearance", type=float, default=None, help="Minimum required clearance in mm (overrides manifest).")
    p_seq.add_argument("--stop-on-first-failure", action="store_true", help="Stop evaluating after the first failing step.")
    _add_precision_flag(p_seq)
    _add_common_output_flags(p_seq)
    p_seq.set_defaults(handler=_cmd_sequence)

    # 7. poses
    p_pos = sub.add_parser("poses", help="Batched SE(3) pose sweep between two parts.")
    p_pos.add_argument("file_a", help="Path to moving part .step/.stp/.stl/.obj file.")
    p_pos.add_argument("file_b", help="Path to reference part .step/.stp/.stl/.obj file.")
    p_pos.add_argument("--transforms", default=None, metavar="PATH", help="Path to .npz/.npy/.json (N,4,4) transforms for file_a.")
    p_pos.add_argument("--transforms-b", default=None, metavar="PATH", help="Optional .npz/.npy/.json (N,4,4) transforms for file_b.")
    p_pos.add_argument("--rotate-axis", default=None, metavar="AXIS", help="Rotation axis (x, y, z, or dx,dy,dz).")
    p_pos.add_argument("--angles", default=None, metavar="S,E,N", help="Rotation angles start,end,count in degrees (e.g. 0,360,180).")
    p_pos.add_argument("--pivot", default=None, metavar="PX,PY,PZ", help="Rotation pivot in mm (default: 0,0,0).")
    p_pos.add_argument("--translate", default=None, metavar="DX,DY,DZ", help="Total linear translation vector in mm.")
    p_pos.add_argument("--steps", type=int, default=None, metavar="N", help="Number of poses for --translate sweep.")
    p_pos.add_argument("--min-clearance", type=float, default=0.0, help="Minimum required clearance in mm (default: 0.0).")
    p_pos.add_argument("--max-dist", type=float, default=None, help="Optional maximum distance cutoff in mm.")
    _add_precision_flag(p_pos)
    _add_common_output_flags(p_pos)
    p_pos.set_defaults(handler=_cmd_poses)

    # 8. wall
    p_wall = sub.add_parser("wall", help="Dense inward-normal ray-cast wall-thickness scan on one part.")
    p_wall.add_argument("file", help="Path to a .step/.stp/.stl/.obj part file.")
    p_wall.add_argument("--min-wall", type=float, default=1.5, help="Minimum allowed wall thickness in mm (default: 1.5).")
    p_wall.add_argument("--samples", type=int, default=60_000, help="Number of stratified surface ray samples (default: 60000).")
    p_wall.add_argument(
        "--max-opening-deg",
        type=float,
        default=DEFAULT_WALL_OPENING_MAX_DEG,
        help=f"Maximum opposing-wall normal opening angle in degrees (default: {DEFAULT_WALL_OPENING_MAX_DEG:g}).",
    )
    _add_precision_flag(p_wall)
    _add_common_output_flags(p_wall)
    p_wall.set_defaults(handler=_cmd_wall)

    # 9. verify
    p_ver = sub.add_parser("verify", help="Run a declarative multi-gate verification manifest JSON.")
    p_ver.add_argument("manifest", help="Path to verification manifest JSON file.")
    p_ver.add_argument("--fail-fast", action="store_true", help="Stop after the first failing gate.")
    _add_precision_flag(p_ver, default=None)
    _add_common_output_flags(p_ver)
    p_ver.set_defaults(handler=_cmd_verify)

    # 10. convert
    p_conv = sub.add_parser("convert", help="Convert .step/.stp, .obj, or ASCII .stl to binary .stl.")
    p_conv.add_argument("input", help="Path to input .step/.stp/.stl/.obj file.")
    p_conv.add_argument("output", help="Path to output binary .stl file.")
    _add_precision_flag(p_conv)
    _add_common_output_flags(p_conv)
    p_conv.set_defaults(handler=_cmd_convert)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit code 0 (PASS/OK), 1 (FAIL), or 2 (usage/input/dep error)."""
    parser = _build_parser()
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    clean_argv = _preprocess_argv(raw_argv)

    try:
        args = parser.parse_args(clean_argv)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0 if exc.code is None else 2

    try:
        with _isolated_execution() as out_stream:
            return int(args.handler(args, out_stream))
    except KeyboardInterrupt:
        print("Error: Interrupted", file=sys.stderr)
        return 130
    except ImportError as exc:
        print(f"Error: {_enrich_import_error(exc)}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
