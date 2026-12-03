# Contributing

## Setup

```bash
git clone https://github.com/Axial-Compute/runout.git
cd runout
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
runout doctor --json
```

## Tests

```bash
pytest -q tests/                             # CUDA (if present) + Warp CPU
CUDA_VISIBLE_DEVICES="" pytest -q tests/     # Warp CPU only
RUNOUT_DISABLE_WARP=1 pytest -q tests/       # Pure NumPy fallback
```

## Invariants

- **FP64 narrowphase:** FP32 is broadphase/screening only. Keep `< 1e-9 mm` parity across `cuda:0`, `cpu`, and `numpy` (including at large offsets like `x = 10,000 mm`).
- **No discrete swept tunneling:** `check_removable_gpu` and `check_assembly_sequence_gpu` must certify continuous intervals without step-size blind spots.
- **Cache invalidation:** All GPU/CPU caches on `GpuBvhPart` must track `_geom_version`.
- **Lazy optional imports:** Never eagerly import `manifold3d`, `nanocct`, `OCP`, `mujoco`, or `mujoco_warp` on `import runout`.

Contributions are submitted under the [Apache-2.0 License](LICENSE).
