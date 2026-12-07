"""Public constants, precision presets, and result dataclasses for runout."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Literal

import numpy as np

OVERLAP_TOL_MM3: float = 0.001
DEFAULT_WALL_OPENING_MAX_DEG: float = 20.0
DEFAULT_CREASE_ANGLE_DEG: float = 30.0
_R2_G1: float = 0.7548776662466927
_R2_G2: float = 0.5698402909980532


def _to_jsonable(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if is_dataclass(value):
        return {f.name: _to_jsonable(getattr(value, f.name)) for f in fields(value)}
    return value


@dataclass(frozen=True)
class PrecisionPreset:
    """Explicit tessellation & chord-guard preset balancing speed vs press-fit sensitivity.

    - ``"draft"``: ``linear_deflection_mm=0.10``, ``angular_deflection_rad=0.35``,
      ``chord_penetration_guard=True``. Fast coarse screening for large assemblies.
    - ``"standard"``: ``linear_deflection_mm=0.03``, ``angular_deflection_rad=0.20``,
      ``chord_penetration_guard=True``. Fast general CAD clearance/assembly verification;
      suppresses curved-cylinder chordal slivers up to ``0.5*(eps_a + eps_b)`` (~0.03 mm).
    - ``"fine"``: ``linear_deflection_mm=0.01``, ``angular_deflection_rad=0.12``,
      ``chord_penetration_guard=False``. Fine tessellation without chord suppression.
    - ``"strict"``: ``linear_deflection_mm=0.005``, ``angular_deflection_rad=0.08``,
      ``chord_penetration_guard=False``. High-accuracy verification without chord suppression
      (equivalent to ``"press_fit"``).
    - ``"press_fit"``: ``linear_deflection_mm=0.005``, ``angular_deflection_rad=0.08``,
      ``chord_penetration_guard=False``. Detects 10-30 um ISO H7/p6 press-fit interferences.
    - ``"metrology"``: ``linear_deflection_mm=0.002``, ``angular_deflection_rad=0.05``,
      ``chord_penetration_guard=False``. Ultra-fine metrology-grade tessellation.
    """

    name: Literal["draft", "standard", "fine", "strict", "press_fit", "metrology"]
    linear_deflection_mm: float
    angular_deflection_rad: float
    chord_penetration_guard: bool


PRECISION_PRESETS: dict[str, PrecisionPreset] = {
    "draft": PrecisionPreset("draft", 0.10, 0.35, True),
    "standard": PrecisionPreset("standard", 0.03, 0.20, True),
    "fine": PrecisionPreset("fine", 0.01, 0.12, False),
    "strict": PrecisionPreset("strict", 0.005, 0.08, False),
    "press_fit": PrecisionPreset("press_fit", 0.005, 0.08, False),
    "metrology": PrecisionPreset("metrology", 0.002, 0.05, False),
}


def resolve_precision_preset(
    precision: str | PrecisionPreset | None,
    *,
    linear_deflection_mm: float | None = None,
    angular_deflection_rad: float | None = None,
    chord_penetration_guard: bool | None = None,
) -> PrecisionPreset:
    """Resolve a precision preset with optional explicit keyword overrides."""
    if precision is None:
        base = PRECISION_PRESETS["standard"]
    elif isinstance(precision, PrecisionPreset):
        if (
            linear_deflection_mm is None
            and angular_deflection_rad is None
            and chord_penetration_guard is None
        ):
            return precision
        base = precision
    else:
        key = str(precision).lower()
        if key not in PRECISION_PRESETS:
            raise ValueError(f"Unknown precision preset {precision!r}; expected one of {tuple(PRECISION_PRESETS)}")
        base = PRECISION_PRESETS[key]
    return PrecisionPreset(
        name=base.name,
        linear_deflection_mm=base.linear_deflection_mm if linear_deflection_mm is None else float(linear_deflection_mm),
        angular_deflection_rad=base.angular_deflection_rad if angular_deflection_rad is None else float(angular_deflection_rad),
        chord_penetration_guard=base.chord_penetration_guard if chord_penetration_guard is None else bool(chord_penetration_guard),
    )


@dataclass(frozen=True)
class PairDistanceResult:
    """Exact FP64 pairwise distance and penetration query result."""

    min_distance_mm: float
    max_penetration_mm: float
    signed_clearance_mm: float
    lower_bound_mm: float
    upper_bound_mm: float
    n_bvh_active_tris: int
    wall_ms: float
    has_strict_crossing: bool = False
    overlap_mm3: float | None = None

    @property
    def signed_distance_mm(self) -> float:
        return self.signed_clearance_mm

    @property
    def is_penetrating(self) -> bool:
        return self.max_penetration_mm > 0.0 or self.has_strict_crossing

    @property
    def is_interior_crossing(self) -> bool:
        return self.has_strict_crossing

    @property
    def is_flush_contact(self) -> bool:
        return (not self.is_penetrating) and (self.min_distance_mm <= 1.0e-5)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class SequenceStepSpec:
    """Typed specification for one step of an assembly sequence."""

    parts: tuple[str, ...]
    direction: tuple[float, float, float]
    travel_mm: float = 200.0
    sliding: tuple[str, ...] = ()
    sliding_step_mm: float | None = None
    step_id: str | None = None


@dataclass
class SequenceStepResult:
    """Result of one swept disassembly/insertion verification step."""

    passed: bool
    status: str
    reason: str
    moving: tuple[str, ...]
    placed: tuple[str, ...]
    outward: tuple[float, float, float]
    blocked_by: str | None
    min_gap_mm: float | None
    failure_t_mm: float | None
    final_overlap_mm3: dict[str, float] = field(default_factory=dict)
    sliding: tuple[str, ...] = ()
    sliding_step_mm: float | None = None
    certified_travel_mm: float | None = None
    n_evals: int = 0
    gpu_evals: int = 0
    wall_ms: float = 0.0
    note: str = ""
    step: int | None = None
    step_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


@dataclass
class AssemblySequenceResult:
    """Aggregated result of a multi-step assembly sequence verification."""

    passed: bool
    status: str
    first_blocked_step: int | None
    blocked_by: str | None
    min_gap_mm: float | None
    failure_t_mm: float | None
    n_evals: int
    wall_ms: float
    per_step: list[SequenceStepResult] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    gpu_evals: int = 0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class KeepOutSpec:
    """Box or cylinder keep-out volume specification."""

    name: str
    kind: Literal["box", "cylinder"]
    min_clearance_mm: float = 0.0
    parts: tuple[str, ...] | None = None
    box_min_mm: tuple[float, float, float] | None = None
    box_max_mm: tuple[float, float, float] | None = None
    origin_mm: tuple[float, float, float] | None = None
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    radius_mm: float = 0.0
    length_mm: float = 0.0
    z_min_mm: float | None = None
    z_max_mm: float | None = None


@dataclass(frozen=True)
class KeepOutCheckResult:
    """Minimum signed clearance and overlap of an assembly against one keep-out volume."""

    name: str
    kind: str
    passed: bool
    min_clearance_mm: float
    required_clearance_mm: float
    closest_part: str | None
    overlap_mm3: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class CoaxialBoreSpec:
    """Coaxial cylindrical bore/shaft alignment specification between two parts."""

    name: str
    part_a: str
    part_b: str
    axis_origin_mm: tuple[float, float, float]
    axis_dir: tuple[float, float, float]
    z_span_a_mm: tuple[float, float]
    z_span_b_mm: tuple[float, float]
    nominal_radius_mm: float
    nominal_radius_b_mm: float | None = None
    radial_search_tol_mm: float = 1.5
    is_bore_a: bool | None = True
    is_bore_b: bool | None = True
    max_axis_offset_mm: float = 0.05
    max_tilt_deg: float = 0.5


@dataclass(frozen=True)
class BoltCircleSpec:
    """Coaxial bolt-circle alignment specification across `n_bolts` holes on two parts."""

    name: str
    part_a: str
    part_b: str
    center_mm: tuple[float, float, float]
    axis_dir: tuple[float, float, float]
    bolt_circle_radius_mm: float
    n_bolts: int
    hole_radius_a_mm: float
    hole_radius_b_mm: float | None = None
    z_span_a_mm: tuple[float, float] = (-1.0e6, 1.0e6)
    z_span_b_mm: tuple[float, float] = (-1.0e6, 1.0e6)
    start_angle_deg: float = 0.0
    ref_x_dir: tuple[float, float, float] | None = None
    radial_search_tol_mm: float = 1.0
    max_axis_offset_mm: float = 0.10
    max_tilt_deg: float = 1.0


@dataclass(frozen=True)
class CoaxialityResult:
    """Measured bore/shaft coaxiality offset and angular tilt."""

    name: str
    part_a: str
    part_b: str
    passed: bool
    axis_offset_mm: float
    tilt_deg: float
    fitted_radius_a_mm: float | None
    fitted_radius_b_mm: float | None
    n_tris_a: int
    n_tris_b: int
    note: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class PairGeometryResult:
    """Static pairwise clearance and overlap result."""

    part_a: str
    part_b: str
    passed: bool
    min_distance_mm: float
    max_penetration_mm: float
    signed_clearance_mm: float
    overlap_mm3: float
    decided_by: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


@dataclass
class StepAssemblyGeometryResult:
    """Complete multi-part static assembly clearance, overlap, keep-out & coaxiality result."""

    passed: bool
    pairs: list[PairGeometryResult]
    max_overlap_mm3: float
    min_clearance_mm: float
    min_keepout_clr_mm: float | None
    keepout_clearances: list[KeepOutCheckResult]
    coaxial_results: list[CoaxialityResult]
    part_components: dict[str, int]
    single_component_violations: list[str]
    n_pairs_total: int
    n_pairs_bvh: int
    n_pairs_boolean: int
    wall_ms: float
    stage_ms: dict[str, float]
    device: str

    @property
    def max_overlap_volume_mm3(self) -> float:
        return self.max_overlap_mm3

    @property
    def problems(self) -> list[str]:
        out: list[str] = []
        for p in self.pairs:
            if not p.passed:
                out.append(
                    f"Pair ({p.part_a}, {p.part_b}): clearance={p.signed_clearance_mm:.4f} mm, "
                    f"overlap={p.overlap_mm3:.4f} mm^3 ({p.decided_by})"
                )
        for ko in self.keepout_clearances:
            if not ko.passed:
                out.append(
                    f"Keep-out {ko.name}: clearance={ko.min_clearance_mm:.4f} mm "
                    f"(req {ko.required_clearance_mm:.4f} mm)"
                )
        for c in self.coaxial_results:
            if not c.passed:
                out.append(f"Coaxial {c.name}: offset={c.axis_offset_mm:.4f} mm, tilt={c.tilt_deg:.3f} deg")
        for sc in self.single_component_violations:
            out.append(f"Part {sc}: disconnected components ({self.part_components.get(sc)})")
        return out

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}


AssemblyGeometryResult = StepAssemblyGeometryResult


@dataclass(frozen=True)
class WallThicknessResult:
    """Dense inward-normal ray-cast wall thickness & slenderness scanner result."""

    passed: bool | None
    thinnest_measured_mm: float
    p01_mm: float
    p05_mm: float
    median_mm: float
    worst_point_a: tuple[float, float, float] | None
    worst_point_b: tuple[float, float, float] | None
    n_rays: int
    n_valid_hits: int
    n_violations: int
    violation_area_frac: float
    slenderness_ratio: float | None
    wall_ms: float
    min_wall_mm: float | None
    max_opening_deg: float
    device: str
    sample_points_mm: np.ndarray | None = None
    sample_chords_mm: np.ndarray | None = None
    sample_valid: np.ndarray | None = None
    sample_origin_tri: np.ndarray | None = None
    sample_hit_tri: np.ndarray | None = None
    worst_origin_tri: int | None = None
    worst_hit_tri: int | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {f.name: _to_jsonable(getattr(self, f.name)) for f in fields(self)}

