"""runout: FP64-exact GPU CAD assembly & manufacturability verification on NVIDIA Warp."""
from __future__ import annotations

from .assembly import (
    check_assembly_geometry_gpu,
    check_step_assembly,
    check_step_assembly_geometry_gpu,
)
from .distance import (
    check_pair_distance,
    overlap_volume_mm3,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_batch_gpu,
    pair_distance_poses_gpu,
)
from .mesh_io import (
    export_overlap_stl,
    load_obj,
    load_part_from_file,
    load_stl,
    overlap_mesh_fp64,
    write_binary_stl,
)
from .part import GpuBvhPart
from .runtime import fp64_precision_self_test, resolve_device, warp_available
from .step_io import extract_step_surface_mesh
from .swept import check_assembly_sequence_gpu, check_removable_gpu, verify_sequence
from .types import (
    AssemblyGeometryResult,
    AssemblySequenceResult,
    BoltCircleSpec,
    CoaxialBoreSpec,
    CoaxialityResult,
    DEFAULT_CREASE_ANGLE_DEG,
    DEFAULT_WALL_OPENING_MAX_DEG,
    KeepOutCheckResult,
    KeepOutSpec,
    OVERLAP_TOL_MM3,
    PRECISION_PRESETS,
    PairDistanceResult,
    PairGeometryResult,
    PrecisionPreset,
    SequenceStepResult,
    SequenceStepSpec,
    StepAssemblyGeometryResult,
    WallThicknessResult,
    resolve_precision_preset,
)
from .wall_thickness import check_wall_thickness, check_wall_thickness_gpu

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "OVERLAP_TOL_MM3",
    "DEFAULT_WALL_OPENING_MAX_DEG",
    "DEFAULT_CREASE_ANGLE_DEG",
    "PRECISION_PRESETS",
    "PrecisionPreset",
    "resolve_precision_preset",
    "warp_available",
    "resolve_device",
    "fp64_precision_self_test",
    "extract_step_surface_mesh",
    "GpuBvhPart",
    "PairDistanceResult",
    "SequenceStepSpec",
    "SequenceStepResult",
    "AssemblySequenceResult",
    "KeepOutSpec",
    "KeepOutCheckResult",
    "CoaxialBoreSpec",
    "BoltCircleSpec",
    "CoaxialityResult",
    "PairGeometryResult",
    "AssemblyGeometryResult",
    "StepAssemblyGeometryResult",
    "WallThicknessResult",
    "overlap_volume_mm3",
    "overlap_mesh_fp64",
    "export_overlap_stl",
    "load_stl",
    "load_obj",
    "write_binary_stl",
    "load_part_from_file",
    "pair_distance_gpu",
    "check_pair_distance",
    "pair_distance_batch_gpu",
    "pair_distance_poses_batch_gpu",
    "pair_distance_poses_gpu",
    "check_removable_gpu",
    "check_assembly_sequence_gpu",
    "verify_sequence",
    "check_assembly_geometry_gpu",
    "check_step_assembly_geometry_gpu",
    "check_step_assembly",
    "check_wall_thickness_gpu",
    "check_wall_thickness",
]
