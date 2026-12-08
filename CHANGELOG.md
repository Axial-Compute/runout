# Changelog

## Unreleased

- Batched axial neighbor lookups in continuous sliding event analysis for faster CPU-side sliding sweeps (#3).
- Accelerated sliding-guide screening in `check_removable_gpu` and `check_assembly_sequence_gpu` via per-vertex+centroid launches, distance-first filtering before winding/parity checks, and cached 48³ harmonic winding-number voxel oracle reuse for non-watertight parts (#2).
- Added lazy undirected edge diagnostics (`open_edges`, `nonmanifold_edges`, `flipped_edges`) to `GpuBvhPart.edge_diagnostics` and `runout info` (JSON + text hints for overlapping CAD bodies) (#2).
- Added explicit sampled-only note on `SequenceStepResult.note` (and `runout swept`/`sequence`/`verify` output) when continuous sliding overlap certification is skipped for non-watertight parts or when `manifold3d` is unavailable (#2).

## 0.1.0 (2026-12-03)

Initial Apache-2.0 release.

- FP64-exact GPU pairwise distance, assembly clearance, keep-outs, coaxiality fits, and optional 3D clash volume/STL export (`manifold3d`).
- Continuous zero-tunneling swept disassembly and multi-step build-order verification (`check_removable_gpu`, `check_assembly_sequence_gpu`).
- Zero-refit batched `SE(3)` pose sweeps (`pair_distance_poses_gpu`, `pair_distance_poses_batch_gpu`).
- Midpoint-confirmed inward-normal wall-thickness ray scanner (`check_wall_thickness_gpu`).
- Zero-copy `runout.mujoco` contact bridge for unmodified `mujoco_warp >= 4.0` (`wp.ScopedCapture()` compatible).
- STL, OBJ, and optional OpenCASCADE 8 STEP loaders; multi-threaded Warp CPU and pure-NumPy fallbacks.
- 10-command CLI (`runout` / `python -m runout`) with strict `--json` output and `0`/`1`/`2` exit codes.
