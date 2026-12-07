"""NVIDIA Warp FP64 runtime detection, precision self-test, and CPU thread-pool utilities."""
from __future__ import annotations

import atexit
import concurrent.futures
import math
import os
import threading
from typing import Any

import numpy as np

try:
    import warp as wp

    _HAS_WARP = True
except Exception:  # pragma: no cover - optional dependency on CPU-only environments
    wp = None  # type: ignore[assignment]
    _HAS_WARP = False

_WARP_INITIALIZED = False
_WARP_INIT_FAILED = False
_WARP_INIT_LOCK = threading.Lock()
_FP64_PROBE_KERNEL: Any = None

_CPU_POOL_LOCK = threading.Lock()
_CPU_POOL: concurrent.futures.ThreadPoolExecutor | None = None
_CPU_POOL_WORKERS: int = 0
_RETIRED_CPU_POOLS: list[concurrent.futures.ThreadPoolExecutor] = []
_LOADED_CPU_MODULES: frozenset[tuple[Any, str]] = frozenset()
_LOADED_CPU_MOD_LOCK = threading.Lock()


def _shutdown_cpu_pools_at_exit() -> None:
    global _CPU_POOL, _CPU_POOL_WORKERS, _RETIRED_CPU_POOLS
    pools: list[concurrent.futures.ThreadPoolExecutor] = []
    if _CPU_POOL is not None:
        pools.append(_CPU_POOL)
        _CPU_POOL = None
        _CPU_POOL_WORKERS = 0
    if _RETIRED_CPU_POOLS:
        pools.extend(_RETIRED_CPU_POOLS)
        _RETIRED_CPU_POOLS = []
    for pool in pools:
        try:
            pool.shutdown(wait=False)
        except Exception:
            pass


atexit.register(_shutdown_cpu_pools_at_exit)


def _reset_cpu_pool_after_fork() -> None:
    global _CPU_POOL, _CPU_POOL_WORKERS, _RETIRED_CPU_POOLS, _CPU_POOL_LOCK, _LOADED_CPU_MOD_LOCK
    global _LOADED_CPU_MODULES, _WARP_INIT_LOCK
    _CPU_POOL_LOCK = threading.Lock()
    _LOADED_CPU_MOD_LOCK = threading.Lock()
    _WARP_INIT_LOCK = threading.Lock()
    _CPU_POOL = None
    _CPU_POOL_WORKERS = 0
    _RETIRED_CPU_POOLS = []
    _LOADED_CPU_MODULES = frozenset()


def _ensure_warp_module_loaded(kernel: Any, device: str) -> None:
    """Compile/load a Warp kernel's module once safely before any concurrent CPU/GPU launch."""
    global _LOADED_CPU_MODULES
    if wp is None or str(device) == "numpy":
        return
    mod = getattr(kernel, "module", None)
    if mod is None:
        return
    key = (mod, str(device))
    if key in _LOADED_CPU_MODULES:
        return
    with _LOADED_CPU_MOD_LOCK:
        if key not in _LOADED_CPU_MODULES:
            wp.load_module(module=mod, device=device)
            _LOADED_CPU_MODULES = _LOADED_CPU_MODULES | {key}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_cpu_pool_after_fork)


def _cpu_worker_count(max_workers: int = 8) -> int:
    """Resolve worker thread count for multi-core CPU execution (`RUNOUT_CPU_THREADS` override)."""
    env_v = os.environ.get("RUNOUT_CPU_THREADS")
    if env_v is not None and env_v.strip():
        try:
            return max(1, int(env_v.strip()))
        except ValueError:
            pass
    ncpu = os.cpu_count() or 1
    return max(1, min(int(max_workers), ncpu))


def _get_cpu_pool(n_tasks: int = 2, max_workers: int = 8) -> concurrent.futures.ThreadPoolExecutor | None:
    """Return a reusable thread pool for GIL-releasing NumPy/SciPy/Warp-CPU work, or None if 1 thread."""
    if n_tasks <= 1:
        return None
    target = _cpu_worker_count(max_workers=max_workers)
    if target <= 1:
        return None
    global _CPU_POOL, _CPU_POOL_WORKERS
    if _CPU_POOL is not None and _CPU_POOL_WORKERS >= target:
        return _CPU_POOL
    with _CPU_POOL_LOCK:
        if _CPU_POOL is not None and _CPU_POOL_WORKERS >= target:
            return _CPU_POOL
        # Never shut down an active shared pool that other threads may still hold;
        # allocate at the default full worker capacity up front so callers requesting
        # smaller max_workers (e.g. 2) and larger max_workers (e.g. 8) share one pool.
        if _CPU_POOL is not None:
            _RETIRED_CPU_POOLS.append(_CPU_POOL)
        pool_workers = max(target, _cpu_worker_count(max_workers=8))
        _CPU_POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=pool_workers, thread_name_prefix="runout-cpu"
        )
        _CPU_POOL_WORKERS = pool_workers
        return _CPU_POOL


def warp_available() -> bool:
    """Return True if warp-lang is installed and not disabled via RUNOUT_DISABLE_WARP=1."""
    global _WARP_INITIALIZED, _WARP_INIT_FAILED
    if os.environ.get("RUNOUT_DISABLE_WARP") == "1" or not _HAS_WARP or _WARP_INIT_FAILED:
        return False
    if not _WARP_INITIALIZED:
        with _WARP_INIT_LOCK:
            if not _WARP_INITIALIZED and not _WARP_INIT_FAILED:
                try:
                    wp.init()
                    _WARP_INITIALIZED = True
                except Exception:  # pragma: no cover - broken/unsupported native Warp runtime
                    _WARP_INIT_FAILED = True
                    return False
    return bool(_WARP_INITIALIZED)


def resolve_device(requested: str | None = None) -> str:
    """Resolve active execution device: 'cuda:0', 'cpu' (Warp), or 'numpy' (fallback)."""
    if requested is not None:
        req = str(requested).strip()
        if req == "numpy":
            return "numpy"
        if req == "auto":
            return resolve_device(None)
        if not warp_available():
            if req == "cpu":
                return "numpy"
            if req == "cuda" or (req.startswith("cuda:") and req[5:].isdigit()):
                raise ValueError(
                    f"Device {req!r} requested, but Warp/CUDA is unavailable "
                    '(install warp-lang with CUDA via `pip install "runout[gpu]"` or use device=\'cpu\'/\'numpy\').'
                )
            raise ValueError(
                f"Unknown device {req!r}; expected 'auto', 'cuda:0', 'cpu', or 'numpy'."
            )
        return str(wp.get_device(req))
    if not warp_available():
        return "numpy"
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def _get_fp64_probe_kernel() -> Any:
    global _FP64_PROBE_KERNEL
    if _FP64_PROBE_KERNEL is not None:
        return _FP64_PROBE_KERNEL
    with _WARP_INIT_LOCK:
        if _FP64_PROBE_KERNEL is None:
            @wp.kernel
            def _fp64_probe(
                xs: wp.array(dtype=wp.float64),
                ys: wp.array(dtype=wp.float64),
                out: wp.array(dtype=wp.float64),
            ) -> None:
                i = wp.tid()
                b = wp.float64(1.0e5)
                out[i] = wp.sqrt(xs[i] * xs[i] + ys[i] * ys[i]) - b

            _FP64_PROBE_KERNEL = _fp64_probe
    return _FP64_PROBE_KERNEL


def fp64_precision_self_test(device: str | None = None) -> dict[str, Any]:
    """Verify strict IEEE-754 FP64 precision (< 1e-14 error) with zero silent FP32 downcasts.

    Evaluates a catastrophic-cancellation-sensitive distance expression:
        d = sqrt((1e5 + 1e-7)^2 + (1e-7)^2) - 1e5
    In FP32 this completely collapses to 0.0 (error ~ 1e-7); in true FP64 error is < 1e-14.
    """
    dev = resolve_device(device)
    base = 1.0e5
    delta = 1.0e-7
    exact = math.hypot(base + delta, delta) - base

    if dev == "numpy":
        x = np.array([base + delta], dtype=np.float64)
        y = np.array([delta], dtype=np.float64)
        got = float((np.sqrt(x * x + y * y) - np.float64(base))[0])
    else:  # pragma: no cover - exercised when warp-lang is installed
        probe = _get_fp64_probe_kernel()
        _ensure_warp_module_loaded(probe, dev)
        xs = wp.array([base + delta], dtype=wp.float64, device=dev)
        ys = wp.array([delta], dtype=wp.float64, device=dev)
        out = wp.zeros(1, dtype=wp.float64, device=dev)
        wp.launch(probe, dim=1, inputs=[xs, ys, out], device=dev)
        got = float(out.numpy()[0])

    abs_err = abs(got - exact)
    rel_err = abs_err / max(abs(exact), 1.0e-30)
    return {
        "device": dev,
        "exact": exact,
        "measured": got,
        "abs_err": abs_err,
        "rel_err": rel_err,
        "passed": abs_err < 1.0e-14,
    }
