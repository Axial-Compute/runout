"""Industrial-grade parametric OpenCASCADE CAD fixtures for ``runout``.

Apache-2.0 — 100% self-contained procedural B-Rep assemblies built directly with
OpenCASCADE via ``nanocct`` (8.0.2+, falling back to ``OCP`` when ``nanocct`` is
not installed).

Assemblies
----------
1. ``build_qdd_actuator``:
   6-part Quasi-Direct-Drive (QDD) robotic actuator (7 parts when
   ``insert_thin_tab=True`` adds the crimson retaining clip blocking ``+Z``
   extraction of ``rotor_shaft``).
2. ``build_compound_gearbox``:
   10-part split-case two-stage compound gearbox parameterized for static
   interference benchmarks and 100-variant design-loop sweeps.
3. ``build_tight_slide_fixture``:
   2-part precision stepped cylindrical guide & shaft fixture supporting:
   - 400:1 tight slide clearance benchmark (``0.20 mm`` over ``80 mm``),
   - ``0.4 mm`` anti-tunneling retaining clip demo at ``z = 47.3 mm``,
   - 20-micron flush vs. interference macro demo at ``x = 1000.0 mm``.
4. ``build_ribbed_dfm_housing``:
   Single-part CNC-machined ribbed gimbal housing with calibrated base flange
   (``6.0 mm``), outer walls (``3.5 mm``), cylindrical bearing boss
   (``2.2 mm`` radial wall), tunable thin structural web (``1.1 mm``), and a
   deep U-shaped cooling/cable channel (``1.8 mm`` air gap between two
   ``4.0 mm`` walls) to test inside-solid midpoint winding verification.

CLI
---
``python -m examples.fixtures_cad --out <dir>``
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_OCCT_CACHE: SimpleNamespace | None = None

_OCCT_REQUIRED_MODULES = (
    "gp",
    "BRepPrimAPI",
    "BRepAlgoAPI",
    "BRepBuilderAPI",
    "BRepCheck",
    "BRepGProp",
    "GProp",
    "Bnd",
    "BRepBndLib",
    "TopExp",
    "TopAbs",
    "STEPControl",
    "IFSelect",
)


def _occt() -> SimpleNamespace:
    """Load OpenCASCADE Python bindings (preferring ``nanocct``, fallback ``OCP``)."""
    global _OCCT_CACHE
    if _OCCT_CACHE is not None:
        return _OCCT_CACHE

    errors: list[str] = []
    for pkg in ("nanocct", "OCP"):
        try:
            mods: dict[str, Any] = {"_backend": pkg}
            for mod_name in _OCCT_REQUIRED_MODULES:
                mods[mod_name] = importlib.import_module(f"{pkg}.{mod_name}")
            try:
                mods["Interface"] = importlib.import_module(f"{pkg}.Interface")
            except ImportError:
                mods["Interface"] = None
            _OCCT_CACHE = SimpleNamespace(**mods)
            return _OCCT_CACHE
        except ImportError as exc:
            errors.append(f"{pkg}: {exc}")

    raise ImportError(
        "Could not import OpenCASCADE Python bindings ('nanocct' or 'OCP'): "
        + "; ".join(errors)
    )


# ---------------------------------------------------------------------------
# Low-level OpenCASCADE solid construction, validation, and STEP export
# ---------------------------------------------------------------------------


def _make_box(
    oc: SimpleNamespace,
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> Any:
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    if not (x1 > x0 and y1 > y0 and z1 > z0):
        raise ValueError(f"Invalid box bounds: lo={lo!r}, hi={hi!r}")
    mk = oc.BRepPrimAPI.BRepPrimAPI_MakeBox(
        oc.gp.gp_Pnt(x0, y0, z0),
        oc.gp.gp_Pnt(x1, y1, z1),
    )
    mk.Build()
    if not mk.IsDone():
        raise RuntimeError(f"BRepPrimAPI_MakeBox failed for lo={lo!r}, hi={hi!r}")
    return mk.Shape()


def _make_cylinder(
    oc: SimpleNamespace,
    origin: tuple[float, float, float],
    axis_dir: tuple[float, float, float],
    radius: float,
    height: float,
) -> Any:
    r = float(radius)
    h = float(height)
    if not (r > 0.0 and h > 0.0):
        raise ValueError(f"Invalid cylinder radius={r}, height={h}")
    ax2 = oc.gp.gp_Ax2(
        oc.gp.gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2])),
        oc.gp.gp_Dir(float(axis_dir[0]), float(axis_dir[1]), float(axis_dir[2])),
    )
    mk = oc.BRepPrimAPI.BRepPrimAPI_MakeCylinder(ax2, r, h)
    mk.Build()
    if not mk.IsDone():
        raise RuntimeError(f"BRepPrimAPI_MakeCylinder failed for r={r}, h={h}")
    return mk.Shape()


def _translate(
    oc: SimpleNamespace,
    shape: Any,
    delta: tuple[float, float, float],
) -> Any:
    dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
    if dx == 0.0 and dy == 0.0 and dz == 0.0:
        return shape
    trsf = oc.gp.gp_Trsf()
    trsf.SetTranslation(oc.gp.gp_Vec(dx, dy, dz))
    mk = oc.BRepBuilderAPI.BRepBuilderAPI_Transform(shape, trsf, True)
    return mk.Shape()


def _rotate(
    oc: SimpleNamespace,
    shape: Any,
    origin: tuple[float, float, float],
    axis_dir: tuple[float, float, float],
    angle_rad: float,
) -> Any:
    ang = float(angle_rad)
    if ang == 0.0:
        return shape
    trsf = oc.gp.gp_Trsf()
    ax1 = oc.gp.gp_Ax1(
        oc.gp.gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2])),
        oc.gp.gp_Dir(float(axis_dir[0]), float(axis_dir[1]), float(axis_dir[2])),
    )
    trsf.SetRotation(ax1, ang)
    mk = oc.BRepBuilderAPI.BRepBuilderAPI_Transform(shape, trsf, True)
    return mk.Shape()


def _fuse(oc: SimpleNamespace, base: Any, tool: Any) -> Any:
    op = oc.BRepAlgoAPI.BRepAlgoAPI_Fuse(base, tool)
    if not op.IsDone():
        raise RuntimeError("BRepAlgoAPI_Fuse failed")
    res = op.Shape()
    if res is None or res.IsNull():
        raise RuntimeError("BRepAlgoAPI_Fuse returned null shape")
    return res


def _cut(oc: SimpleNamespace, base: Any, tool: Any) -> Any:
    op = oc.BRepAlgoAPI.BRepAlgoAPI_Cut(base, tool)
    if not op.IsDone():
        raise RuntimeError("BRepAlgoAPI_Cut failed")
    res = op.Shape()
    if res is None or res.IsNull():
        raise RuntimeError("BRepAlgoAPI_Cut returned null shape")
    return res


def _shape_volume_and_centroid(
    oc: SimpleNamespace,
    shape: Any,
) -> tuple[float, list[float]]:
    gprops = oc.GProp.GProp_GProps()
    vol_fn = getattr(oc.BRepGProp.BRepGProp, "VolumeProperties_s", None) or getattr(
        oc.BRepGProp.BRepGProp, "VolumeProperties"
    )
    vol_fn(shape, gprops)
    vol = float(gprops.Mass())
    if abs(vol) > 1.0e-18:
        com = gprops.CentreOfMass()
        centroid = [float(com.X()), float(com.Y()), float(com.Z())]
    else:
        centroid = [0.0, 0.0, 0.0]
    return vol, centroid


def _shape_bbox(oc: SimpleNamespace, shape: Any) -> tuple[list[float], list[float]]:
    bbox = oc.Bnd.Bnd_Box()
    bnd_cls = oc.BRepBndLib.BRepBndLib
    add_opt = getattr(bnd_cls, "AddOptimal_s", None) or getattr(
        bnd_cls, "AddOptimal", None
    )
    if add_opt is not None:
        try:
            add_opt(shape, bbox, False, False)
        except TypeError:
            add_opt(shape, bbox)
    else:
        add_fn = getattr(bnd_cls, "Add_s", None) or getattr(bnd_cls, "Add")
        add_fn(shape, bbox)

    if hasattr(bbox, "CornerMin") and hasattr(bbox, "CornerMax"):
        p_min = bbox.CornerMin()
        p_max = bbox.CornerMax()
        lo = [float(p_min.X()), float(p_min.Y()), float(p_min.Z())]
        hi = [float(p_max.X()), float(p_max.Y()), float(p_max.Z())]
    else:
        x0, y0, z0, x1, y1, z1 = bbox.Get()
        lo = [float(x0), float(y0), float(z0)]
        hi = [float(x1), float(y1), float(z1)]
    return lo, hi


def _count_solids(oc: SimpleNamespace, shape: Any) -> int:
    solid_enum = getattr(oc.TopAbs, "TopAbs_SOLID", None)
    if solid_enum is None:
        solid_enum = oc.TopAbs.TopAbs_ShapeEnum.TopAbs_SOLID
    exp = oc.TopExp.TopExp_Explorer(shape, solid_enum)
    n = 0
    while exp.More():
        n += 1
        exp.Next()
    return n


def _revolve_profile_z(
    oc: SimpleNamespace,
    pts_rz: list[tuple[float, float]],
) -> Any:
    """Revolve a closed 2D ``(r, z)`` polygon (``r > 0``) around ``+Z``.

    Enforces strictly positive radius to prevent degenerate axis poles and
    automatically normalizes polygon winding so outward face normals produce a
    strictly positive closed solid volume.
    """
    cleaned: list[tuple[float, float]] = []
    for r, z in pts_rz:
        rf, zf = float(r), float(z)
        if rf <= 1.0e-4:
            raise ValueError(
                f"Revolve profile requires strictly positive radius r > 0, got {rf}"
            )
        if not cleaned or (
            abs(rf - cleaned[-1][0]) > 1.0e-9 or abs(zf - cleaned[-1][1]) > 1.0e-9
        ):
            cleaned.append((rf, zf))
    if (
        len(cleaned) >= 2
        and abs(cleaned[0][0] - cleaned[-1][0]) <= 1.0e-9
        and abs(cleaned[0][1] - cleaned[-1][1]) <= 1.0e-9
    ):
        cleaned.pop()
    if len(cleaned) < 3:
        raise ValueError("Revolve profile requires at least 3 distinct vertices")

    def _build(pts: list[tuple[float, float]]) -> Any:
        poly = oc.BRepBuilderAPI.BRepBuilderAPI_MakePolygon()
        for r, z in pts:
            poly.Add(oc.gp.gp_Pnt(r, 0.0, z))
        poly.Close()
        if not poly.IsDone():
            raise RuntimeError("BRepBuilderAPI_MakePolygon failed")
        mk_face = oc.BRepBuilderAPI.BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if not mk_face.IsDone():
            raise RuntimeError("BRepBuilderAPI_MakeFace failed")
        ax1 = oc.gp.gp_Ax1(
            oc.gp.gp_Pnt(0.0, 0.0, 0.0),
            oc.gp.gp_Dir(0.0, 0.0, 1.0),
        )
        # Strictly 2-argument call to avoid bool/float overload ambiguity.
        mk_rev = oc.BRepPrimAPI.BRepPrimAPI_MakeRevol(mk_face.Face(), ax1)
        mk_rev.Build()
        if not mk_rev.IsDone():
            raise RuntimeError("BRepPrimAPI_MakeRevol failed")
        return mk_rev.Shape()

    shape = _build(cleaned)
    vol, _ = _shape_volume_and_centroid(oc, shape)
    if vol < 0.0:
        shape = _build(list(reversed(cleaned)))
        vol, _ = _shape_volume_and_centroid(oc, shape)
    if vol <= 0.0:
        raise RuntimeError(f"Revolved solid has non-positive volume: {vol}")
    return shape


def _cut_bolt_circle_z(
    oc: SimpleNamespace,
    shape: Any,
    *,
    count: int,
    bcd_mm: float,
    hole_dia_mm: float,
    z_start_mm: float,
    z_end_mm: float,
    start_angle_deg: float = 30.0,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> Any:
    """Cut a circular bolt pattern along ``+Z`` (offset from seam edge by default)."""
    r_bc = 0.5 * float(bcd_mm)
    r_hole = 0.5 * float(hole_dia_mm)
    h = float(z_end_mm) - float(z_start_mm)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    res = shape
    for i in range(int(count)):
        ang = math.radians(start_angle_deg + i * (360.0 / float(count)))
        hx = cx + r_bc * math.cos(ang)
        hy = cy + r_bc * math.sin(ang)
        cyl = _make_cylinder(oc, (hx, hy, float(z_start_mm)), (0.0, 0.0, 1.0), r_hole, h)
        res = _cut(oc, res, cyl)
    return res


def _export_part_step(
    oc: SimpleNamespace,
    shape: Any,
    step_path: Path,
    *,
    material: str,
    part_name: str,
) -> dict[str, Any]:
    """Validate solid B-Rep integrity, export STEP (mm), and return part metadata."""
    step_path = Path(step_path)
    step_path.parent.mkdir(parents=True, exist_ok=True)

    valid_brep = bool(oc.BRepCheck.BRepCheck_Analyzer(shape).IsValid())
    n_solids = _count_solids(oc, shape)
    vol_mm3, centroid_mm = _shape_volume_and_centroid(oc, shape)
    lo_mm, hi_mm = _shape_bbox(oc, shape)

    if not valid_brep:
        raise RuntimeError(f"Part {part_name!r} failed BRepCheck_Analyzer validation")
    if n_solids != 1:
        raise RuntimeError(
            f"Part {part_name!r} expected exactly 1 closed solid, found {n_solids}"
        )
    if not (math.isfinite(vol_mm3) and vol_mm3 > 0.0):
        raise RuntimeError(f"Part {part_name!r} has invalid volume {vol_mm3!r} mm^3")

    if getattr(oc, "Interface", None) is not None:
        static_cls = getattr(oc.Interface, "Interface_Static", None)
        if static_cls is not None:
            setter = getattr(static_cls, "SetCVal_s", None) or getattr(
                static_cls, "SetCVal", None
            )
            if setter is not None:
                try:
                    setter("write.step.unit", "MM")
                except Exception:
                    pass

    as_is = getattr(oc.STEPControl, "STEPControl_AsIs", None)
    if as_is is None:
        as_is = oc.STEPControl.STEPControl_StepModelType.STEPControl_AsIs
    ret_done = getattr(oc.IFSelect, "IFSelect_RetDone", None)
    if ret_done is None:
        ret_done = oc.IFSelect.IFSelect_ReturnStatus.IFSelect_RetDone

    writer = oc.STEPControl.STEPControl_Writer()
    if writer.Transfer(shape, as_is) != ret_done:
        raise RuntimeError(f"STEPControl_Writer.Transfer failed for {part_name!r}")
    if writer.Write(str(step_path)) != ret_done:
        raise RuntimeError(f"STEPControl_Writer.Write failed for {step_path}")

    return {
        "step_path": step_path,
        "material": material,
        "volume_mm3": float(vol_mm3),
        "centroid_mm": centroid_mm,
        "bbox_min_mm": lo_mm,
        "bbox_max_mm": hi_mm,
        "solid_count": n_solids,
        "valid_brep": valid_brep,
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# 1. Quasi-Direct-Drive (QDD) Robotic Actuator (6 parts + optional thin clip)
# ---------------------------------------------------------------------------


def build_qdd_actuator(
    out_dir: str | Path,
    *,
    insert_thin_tab: bool = False,
    tab_thickness_mm: float = 0.5,
    tab_z_mm: float = 24.0,
    collision_shift_mm: float = 0.0,
) -> dict[str, Any]:
    """Build a 6-part CNC Quasi-Direct-Drive (QDD) robotic actuator assembly.

    Axial stack-up (coaxial on ``Z``):
    - ``rear_cover``:     ``z in [-7.0, 0.0]`` (flush on housing rear face)
    - ``stator_housing``: ``z in [0.0, 48.0]`` with stepped monotonic bores:
      rear bearing seat ``ID=32 mm`` (``z in [0, 10]``), main bearing seat
      ``ID=42 mm`` (``z in [10, 21]``), stator pocket ``ID=82 mm`` (``z in [21, 48]``)
    - ``spacer_ring``:    ``z in [10.0, 15.0]`` (brass preload ring inside 42 mm bore)
    - ``rotor_shaft``:    ``z in [0.5, 62.5]`` (``L=62 mm``, ``ID=18 mm`` hollow bore,
      ``0.20 mm`` radial clearances on both bearing journals, ``7.0 mm`` stator air gap,
      and a ``0.8 mm`` Hall-sensor/flux lip at ``z in [21.5, 22.3]``, ``OD=74 mm``)
    - ``output_carrier``: ``z in [36.5, 57.5]`` (``OD=76 mm`` flange seated flush on
      rotor drum at ``z=36.5``, keyed output hub ``OD=42.4 mm`` extending through
      ``front_cap`` bore)
    - ``front_cap``:      ``z in [48.0, 56.0]`` (flush on housing front face,
      ``ID=44 mm`` pass-through bore clearing carrier hub)
    - Optional ``retaining_clip`` (``insert_thin_tab=True``): razor-thin
      ``tab_thickness_mm`` (default ``0.5 mm``) radial clip at
      ``z in [tab_z_mm, tab_z_mm + tab_thickness_mm]`` protruding to ``r=35.5 mm``
      (clears ``R=34 mm`` magnet drum at ``t=0``, catches ``R=37 mm`` sensor lip
      during ``+Z`` extraction over a narrow ``0.8 + tab_thickness_mm`` window).
    """
    if tab_thickness_mm <= 0.0:
        raise ValueError(f"tab_thickness_mm must be > 0, got {tab_thickness_mm}")
    if insert_thin_tab and not (22.6 <= tab_z_mm <= 36.0 - tab_thickness_mm):
        raise ValueError(
            f"tab_z_mm={tab_z_mm} must lie in [22.6, {36.0 - tab_thickness_mm:.2f}] "
            "to remain clear at t=0 and block rotor_shaft +Z extraction"
        )
    if collision_shift_mm < 0.0:
        raise ValueError(f"collision_shift_mm must be >= 0, got {collision_shift_mm}")

    oc = _occt()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. stator_housing (OD 104 mm barrel, OD 120 mm rear flange, 12 cooling fins)
    stator_profile = [
        (16.0, 0.0),
        (59.2, 0.0),
        (60.0, 0.8),
        (60.0, 5.2),
        (59.2, 6.0),
        (52.0, 6.0),
        (52.0, 47.0),
        (51.0, 48.0),
        (41.0, 48.0),
        (41.0, 21.0),
        (21.0, 21.0),
        (21.0, 10.0),
        (16.0, 10.0),
    ]
    stator = _revolve_profile_z(oc, stator_profile)

    # 12 external radial cooling ribs placed at 15, 45, ..., 345 deg so flange
    # bolts at 30, 90, ..., 330 deg sit centered in valleys between ribs.
    fin_template = _make_box(oc, (49.0, -2.0, 8.5), (55.5, 2.0, 44.5))
    for i in range(12):
        ang = math.radians(15.0 + i * 30.0)
        fin = _rotate(oc, fin_template, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), ang)
        stator = _fuse(oc, stator, fin)

    # 6x M5 rear flange mounting holes on 112 mm BCD
    stator = _cut_bolt_circle_z(
        oc,
        stator,
        count=6,
        bcd_mm=112.0,
        hole_dia_mm=5.5,
        z_start_mm=-1.0,
        z_end_mm=7.0,
        start_angle_deg=30.0,
    )
    # 6x M4 front cap tapped holes on 94 mm BCD
    stator = _cut_bolt_circle_z(
        oc,
        stator,
        count=6,
        bcd_mm=94.0,
        hole_dia_mm=4.4,
        z_start_mm=38.0,
        z_end_mm=49.0,
        start_angle_deg=30.0,
    )
    # 6x M4 rear cover tapped holes on 86 mm BCD
    stator = _cut_bolt_circle_z(
        oc,
        stator,
        count=6,
        bcd_mm=86.0,
        hole_dia_mm=4.2,
        z_start_mm=-1.0,
        z_end_mm=8.0,
        start_angle_deg=30.0,
    )

    # 2. spacer_ring (precision brass preload spacer inside 42 mm bore)
    spacer_profile = [
        (16.5, 10.3),
        (16.8, 10.0),
        (20.4, 10.0),
        (20.7, 10.3),
        (20.7, 14.7),
        (20.4, 15.0),
        (16.8, 15.0),
        (16.5, 14.7),
    ]
    spacer = _revolve_profile_z(oc, spacer_profile)

    # 3. rotor_shaft (L=62 mm hollow stepped drive shaft, ID=18 mm)
    rotor_profile = [
        (9.0, 0.5),
        (15.4, 0.5),
        (15.8, 0.9),
        (15.8, 15.0),
        (20.8, 15.0),
        (20.8, 21.5),
        (37.0, 21.5),
        (37.0, 22.3),
        (34.0, 22.3),
        (34.0, 36.5),
        (18.0, 36.5),
        (18.0, 61.9),
        (17.4, 62.5),
        (9.0, 62.5),
    ]
    rotor = _revolve_profile_z(oc, rotor_profile)
    if collision_shift_mm > 0.0:
        # Drive rotor shoulder into flush-seated spacer_ring by exact collision_shift_mm
        rotor = _translate(oc, rotor, (0.0, 0.0, -float(collision_shift_mm)))

    # 4. output_carrier (OD=76 mm planetary output flange + keyed hub)
    carrier_profile = [
        (18.2, 36.5),
        (37.2, 36.5),
        (38.0, 37.3),
        (38.0, 45.7),
        (37.2, 46.5),
        (21.2, 46.5),
        (21.2, 56.9),
        (20.6, 57.5),
        (18.2, 57.5),
    ]
    carrier = _revolve_profile_z(oc, carrier_profile)
    carrier = _cut_bolt_circle_z(
        oc,
        carrier,
        count=6,
        bcd_mm=58.0,
        hole_dia_mm=5.0,
        z_start_mm=35.5,
        z_end_mm=47.5,
        start_angle_deg=30.0,
    )
    # Keyway slot in central hub bore along +Y (1.5 mm radial depth)
    keyway = _make_box(oc, (-2.0, 17.0, 35.5), (2.0, 19.7, 58.5))
    carrier = _cut(oc, carrier, keyway)

    # 5. front_cap (OD=104 mm, t=8 mm, ID=44 mm bore, seated flush at z=48 mm)
    front_cap_profile = [
        (22.0, 48.0),
        (52.0, 48.0),
        (52.0, 54.8),
        (50.8, 56.0),
        (22.6, 56.0),
        (22.0, 55.4),
    ]
    front_cap = _revolve_profile_z(oc, front_cap_profile)
    front_cap = _cut_bolt_circle_z(
        oc,
        front_cap,
        count=6,
        bcd_mm=94.0,
        hole_dia_mm=4.5,
        z_start_mm=47.0,
        z_end_mm=57.0,
        start_angle_deg=30.0,
    )
    front_cap = _cut_bolt_circle_z(
        oc,
        front_cap,
        count=6,
        bcd_mm=94.0,
        hole_dia_mm=7.2,
        z_start_mm=53.0,
        z_end_mm=57.0,
        start_angle_deg=30.0,
    )

    # 6. rear_cover (OD=96 mm, t=7 mm, recessed encoder & cable relief pocket)
    rear_base = _make_cylinder(oc, (0.0, 0.0, -5.8), (0.0, 0.0, 1.0), 48.0, 5.8)
    rear_step = _make_cylinder(oc, (0.0, 0.0, -7.0), (0.0, 0.0, 1.0), 46.0, 2.0)
    rear_cover = _fuse(oc, rear_base, rear_step)
    encoder_pocket = _make_cylinder(oc, (0.0, 0.0, -3.5), (0.0, 0.0, 1.0), 18.0, 4.5)
    rear_cover = _cut(oc, rear_cover, encoder_pocket)
    # Cable relief channel along +X (centered between bolts at +/-30 deg; shallower
    # than encoder pocket so no coplanar cut faces occur)
    cable_channel = _make_box(oc, (14.0, -6.5, -3.0), (50.0, 6.5, 1.0))
    rear_cover = _cut(oc, rear_cover, cable_channel)
    rear_cover = _cut_bolt_circle_z(
        oc,
        rear_cover,
        count=6,
        bcd_mm=86.0,
        hole_dia_mm=4.5,
        z_start_mm=-8.0,
        z_end_mm=1.0,
        start_angle_deg=30.0,
    )

    shapes_and_mats: list[tuple[str, Any, str]] = [
        ("stator_housing", stator, "machined_aluminum"),
        ("rotor_shaft", rotor, "hardened_steel"),
        ("output_carrier", carrier, "anodized_titanium"),
        ("front_cap", front_cap, "anodized_slate"),
        ("rear_cover", rear_cover, "anodized_slate"),
        ("spacer_ring", spacer, "machined_brass"),
    ]

    if insert_thin_tab:
        # Max corner radius = sqrt(4.0^2 + 40.4^2) = 40.597 mm < 41.0 mm stator bore;
        # inner tip y=35.5 mm clears R=34.0 mm drum by 1.5 mm and blocks R=37.0 mm lip.
        clip = _make_box(
            oc,
            (-4.0, 35.5, float(tab_z_mm)),
            (4.0, 40.4, float(tab_z_mm) + float(tab_thickness_mm)),
        )
        shapes_and_mats.append(("retaining_clip", clip, "crimson_clip"))

    parts: dict[str, dict[str, Any]] = {}
    for name, shp, mat in shapes_and_mats:
        parts[name] = _export_part_step(
            oc, shp, out_path / f"{name}.step", material=mat, part_name=name
        )

    sequence_steps = [
        {
            "parts": ("rotor_shaft",),
            "moving": "rotor_shaft",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Insert hollow rotor shaft along -Z (withdraw along +Z) through 0.20 mm clearance bores",
        },
        {
            "parts": ("output_carrier",),
            "moving": "output_carrier",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Insert planetary output carrier along -Z onto rotor drum",
        },
        {
            "parts": ("front_cap",),
            "moving": "front_cap",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Insert front retaining cap along -Z over carrier hub",
        },
        {
            "parts": ("rear_cover",),
            "moving": "rear_cover",
            "outward": [0.0, 0.0, -1.0],
            "direction": [0.0, 0.0, 1.0],
            "travel_mm": 80.0,
            "note": "Insert rear encoder cover along +Z onto housing rear face",
        },
    ]

    lip_front_z = 22.3 - float(collision_shift_mm)
    lip_rear_z = 21.5 - float(collision_shift_mm)
    expected_failure_t = float(tab_z_mm - lip_front_z) if insert_thin_tab else None
    expected_window = (
        [float(tab_z_mm - lip_front_z), float(tab_z_mm + tab_thickness_mm - lip_rear_z)]
        if insert_thin_tab
        else None
    )
    expected_static_passed = bool(collision_shift_mm == 0.0)
    expected_sequence_passed = bool(expected_static_passed and not insert_thin_tab)

    return {
        "name": "qdd_actuator",
        "out_dir": out_path,
        "parts": parts,
        "materials": {k: v["material"] for k, v in parts.items()},
        "sequence_steps": sequence_steps,
        "coaxial_specs": [
            {
                "name": "rear_bearing_seat",
                "outer_part": "stator_housing",
                "inner_part": "rotor_shaft",
                "axis_origin_mm": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "bore_id_mm": 32.0,
                "shaft_od_mm": 31.6,
                "radial_clearance_mm": 0.20,
                "z_range_mm": [0.5, 10.0],
            },
            {
                "name": "main_bearing_seat",
                "outer_part": "stator_housing",
                "inner_part": "rotor_shaft",
                "axis_origin_mm": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "bore_id_mm": 42.0,
                "shaft_od_mm": 41.6,
                "radial_clearance_mm": 0.20,
                "z_range_mm": [15.0, 21.0],
            },
            {
                "name": "stator_air_gap",
                "outer_part": "stator_housing",
                "inner_part": "rotor_shaft",
                "axis_origin_mm": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "bore_id_mm": 82.0,
                "shaft_od_mm": 68.0,
                "radial_clearance_mm": 7.0,
                "z_range_mm": [22.3, 36.5],
            },
            {
                "name": "carrier_shaft_fit",
                "outer_part": "output_carrier",
                "inner_part": "rotor_shaft",
                "axis_origin_mm": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "bore_id_mm": 36.4,
                "shaft_od_mm": 36.0,
                "radial_clearance_mm": 0.20,
                "z_range_mm": [36.5, 57.5],
            },
            {
                "name": "front_cap_passthrough",
                "outer_part": "front_cap",
                "inner_part": "output_carrier",
                "axis_origin_mm": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "bore_id_mm": 44.0,
                "shaft_od_mm": 42.4,
                "radial_clearance_mm": 0.80,
                "z_range_mm": [48.0, 56.0],
            },
        ],
        "bolt_circles": [
            {"part": "stator_housing", "feature": "rear_mount_flange", "count": 6, "bcd_mm": 112.0, "hole_dia_mm": 5.5},
            {"part": "front_cap", "feature": "front_cap_mount", "count": 6, "bcd_mm": 94.0, "hole_dia_mm": 4.5},
            {"part": "rear_cover", "feature": "rear_cover_mount", "count": 6, "bcd_mm": 86.0, "hole_dia_mm": 4.5},
            {"part": "output_carrier", "feature": "planetary_output_mount", "count": 6, "bcd_mm": 58.0, "hole_dia_mm": 5.0},
        ],
        "params": {
            "insert_thin_tab": bool(insert_thin_tab),
            "tab_thickness_mm": float(tab_thickness_mm),
            "tab_z_mm": float(tab_z_mm),
            "collision_shift_mm": float(collision_shift_mm),
        },
        "ground_truth": {
            "expected_passed": expected_sequence_passed,
            "expected_static_passed": expected_static_passed,
            "expected_sequence_passed": expected_sequence_passed,
            "expected_blocked_step": "rotor_shaft" if insert_thin_tab else None,
            "thin_tab_part": "retaining_clip" if insert_thin_tab else None,
            "expected_failure_t_mm": expected_failure_t,
            "expected_collision_window_mm": expected_window,
            "radial_clearance_mm": 0.20,
            "stator_air_gap_mm": 7.0,
            "collision_shift_mm": float(collision_shift_mm),
            "insert_thin_tab": bool(insert_thin_tab),
            "tab_thickness_mm": float(tab_thickness_mm) if insert_thin_tab else None,
            "tab_z_mm": float(tab_z_mm) if insert_thin_tab else None,
        },
    }


# ---------------------------------------------------------------------------
# 2. Industrial 10-Part Split-Case Compound Gearbox
# ---------------------------------------------------------------------------


def build_compound_gearbox(
    out_dir: str | Path,
    *,
    shaft_center_offset_mm: float = 0.0,
    wall_thickness_mm: float = 4.0,
    bore_clearance_mm: float = 0.25,
    collision_mm: float = 0.0,
) -> dict[str, Any]:
    """Build a 10-part split-case two-stage compound gearbox.

    Coordinate frame:
    - Split plane at ``z = 0.0`` (``housing_lower`` in ``z <= 0``, ``housing_upper`` in ``z >= 0``).
    - Three parallel shafts along ``+Y`` centered at ``z = 0.0``, spaced along ``X``:
      ``x_in = -CD``, ``x_lay`` near ``0``, ``x_out = +CD`` where
      ``CD = 48.0 + shaft_center_offset_mm``.
    - Stage 1 (``y in [-22, -6]``): ``shaft_input`` pinion (``R=17.5``) meshes toward
      ``shaft_lay`` gear (``R=30.0``). Nominal radial gap = ``CD - 47.5 = 0.50 mm``.
    - Stage 2 (``y in [+6, +22]``): ``shaft_lay`` pinion (``R=17.5``) meshes toward
      ``shaft_output`` gear (``R=30.0``). When ``collision_mm > 0.0``, ``shaft_lay``
      (with its saddle) shifts in ``+X`` so the Stage-2 gear blanks physically overlap
      by exactly ``collision_mm``.
    """
    cd = 48.0 + float(shaft_center_offset_mm)
    t_wall = float(wall_thickness_mm)
    c_bore = float(bore_clearance_mm)
    col = float(collision_mm)

    if cd < 36.0:
        raise ValueError(f"Center distance CD={cd} mm must be >= 36.0 mm")
    if t_wall < 1.5:
        raise ValueError(f"wall_thickness_mm={t_wall} must be >= 1.5 mm")
    if col < 0.0 or col > 6.0:
        raise ValueError(f"collision_mm={col} must lie in [0.0, 6.0]")

    r_bore = 12.0
    r_journal = r_bore - c_bore
    if r_journal <= 4.0:
        raise ValueError(f"bore_clearance_mm={c_bore} yields invalid journal radius {r_journal}")

    oc = _occt()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    r_pinion = 17.5
    r_gear = 30.0
    nominal_gap = cd - (r_pinion + r_gear)

    x_in = -cd
    x_out = +cd
    x_lay = (max(0.0, nominal_gap) + col) if col > 0.0 else 0.0

    # Internal oil cavity and parametric housing outer envelope
    x_cav_half = cd + 36.0
    y_cav_half = 28.0
    z_cav_half = 35.0
    y_wall = max(12.0, t_wall + 8.0)

    x_outer = x_cav_half + t_wall
    y_outer = y_cav_half + y_wall
    z_outer = z_cav_half + t_wall

    # --- 1. housing_lower (z in [-z_outer, 0.0]) ---
    lower = _make_box(oc, (-x_outer, -y_outer, -z_outer - 1.0), (x_outer, y_outer, 2.0))
    # Split-plane side flanges (inset in Y to avoid coplanar Y faces)
    flange_y = y_outer - 2.0
    for sign in (-1.0, 1.0):
        fx0, fx1 = (
            (-x_outer - 10.0, -x_outer + 1.0)
            if sign < 0
            else (x_outer - 1.0, x_outer + 10.0)
        )
        lower = _fuse(oc, lower, _make_box(oc, (fx0, -flange_y, -6.0), (fx1, flange_y, 2.0)))
        # Bottom mounting feet
        mx0, mx1 = (
            (-x_outer - 14.0, -x_outer + 1.0)
            if sign < 0
            else (x_outer - 1.0, x_outer + 14.0)
        )
        lower = _fuse(
            oc,
            lower,
            _make_box(oc, (mx0, -flange_y, -z_outer - 1.0), (mx1, flange_y, -z_outer + 7.0)),
        )

    # External vertical stiffening ribs on front & rear faces strictly below caps (z <= -24)
    for rx in (-0.5 * cd, 0.5 * cd):
        for y0, y1 in ((-y_outer - 3.0, -y_outer + 1.0), (y_outer - 1.0, y_outer + 3.0)):
            rib = _make_box(oc, (rx - 2.0, y0, -z_outer + 2.0), (rx + 2.0, y1, -24.0))
            lower = _fuse(oc, lower, rib)

    # Cut oil cavity and 3 semi-cylindrical bearing saddles
    lower = _cut(
        oc,
        lower,
        _make_box(oc, (-x_cav_half, -y_cav_half, -z_cav_half), (x_cav_half, y_cav_half, 4.0)),
    )
    for sx in (x_in, x_lay, x_out):
        bore_cyl = _make_cylinder(
            oc,
            (sx, -y_outer - 5.0, 0.0),
            (0.0, 1.0, 0.0),
            r_bore,
            2.0 * y_outer + 10.0,
        )
        lower = _cut(oc, lower, bore_cyl)

    # Clean single planar trim at z = 0.0 (split plane) and z = -z_outer (base plane)
    lower = _cut(
        oc,
        lower,
        _make_box(oc, (-x_outer - 25.0, -y_outer - 10.0, 0.0), (x_outer + 25.0, y_outer + 10.0, 10.0)),
    )
    lower = _cut(
        oc,
        lower,
        _make_box(
            oc,
            (-x_outer - 25.0, -y_outer - 10.0, -z_outer - 10.0),
            (x_outer + 25.0, y_outer + 10.0, -z_outer),
        ),
    )

    # 6 split-flange bolt holes & 4 bottom foot mounting holes
    for sx in (-(x_outer + 5.0), +(x_outer + 5.0)):
        for by in (-24.0, 0.0, 24.0):
            hole = _make_cylinder(oc, (sx, by, -8.0), (0.0, 0.0, 1.0), 2.75, 10.0)
            lower = _cut(oc, lower, hole)
    for sx in (-(x_outer + 7.5), +(x_outer + 7.5)):
        for by in (-24.0, 24.0):
            hole = _make_cylinder(oc, (sx, by, -z_outer - 2.0), (0.0, 0.0, 1.0), 3.3, 11.0)
            lower = _cut(oc, lower, hole)

    # --- 2. housing_upper (z in [0.0, +z_outer]) ---
    upper = _make_box(oc, (-x_outer, -y_outer, -2.0), (x_outer, y_outer, z_outer))
    for sign in (-1.0, 1.0):
        fx0, fx1 = (
            (-x_outer - 10.0, -x_outer + 1.0)
            if sign < 0
            else (x_outer - 1.0, x_outer + 10.0)
        )
        upper = _fuse(oc, upper, _make_box(oc, (fx0, -flange_y, -2.0), (fx1, flange_y, 6.0)))

    upper = _cut(
        oc,
        upper,
        _make_box(oc, (-x_cav_half, -y_cav_half, -4.0), (x_cav_half, y_cav_half, z_cav_half)),
    )
    for sx in (x_in, x_lay, x_out):
        bore_cyl = _make_cylinder(
            oc,
            (sx, -y_outer - 5.0, 0.0),
            (0.0, 1.0, 0.0),
            r_bore,
            2.0 * y_outer + 10.0,
        )
        upper = _cut(oc, upper, bore_cyl)

    # Clean single planar split trim at z = 0.0
    upper = _cut(
        oc,
        upper,
        _make_box(
            oc,
            (-x_outer - 25.0, -y_outer - 10.0, -10.0),
            (x_outer + 25.0, y_outer + 10.0, 0.0),
        ),
    )
    # Top inspection port cutout + 4 cover mounting holes
    upper = _cut(
        oc,
        upper,
        _make_box(oc, (-30.0, -15.0, z_cav_half - 2.0), (30.0, 15.0, z_outer + 2.0)),
    )
    for bx in (-35.0, 35.0):
        for by in (-18.5, 18.5):
            hole = _make_cylinder(
                oc, (bx, by, z_cav_half - 2.0), (0.0, 0.0, 1.0), 2.2, t_wall + 4.0
            )
            upper = _cut(oc, upper, hole)
    for sx in (-(x_outer + 5.0), +(x_outer + 5.0)):
        for by in (-24.0, 0.0, 24.0):
            hole = _make_cylinder(oc, (sx, by, -2.0), (0.0, 0.0, 1.0), 2.75, 10.0)
            upper = _cut(oc, upper, hole)

    # --- 3, 4, 5. Three parallel stepped shafts with integral gear blanks ---
    # shaft_input
    shaft_input = _make_cylinder(
        oc, (x_in, -y_outer + 1.0, 0.0), (0.0, 1.0, 0.0), r_journal, 2.0 * y_outer + 27.0
    )
    shaft_input = _fuse(
        oc,
        shaft_input,
        _make_cylinder(oc, (x_in, -22.0, 0.0), (0.0, 1.0, 0.0), r_pinion, 16.0),
    )
    shaft_input = _fuse(
        oc,
        shaft_input,
        _make_cylinder(oc, (x_in, -27.5, 0.0), (0.0, 1.0, 0.0), 14.5, 6.5),
    )

    # shaft_lay (internal countershaft carrying Stage-1 gear and Stage-2 pinion)
    shaft_lay = _make_cylinder(
        oc, (x_lay, -y_outer + 1.0, 0.0), (0.0, 1.0, 0.0), r_journal, 2.0 * y_outer - 2.0
    )
    shaft_lay = _fuse(
        oc,
        shaft_lay,
        _make_cylinder(oc, (x_lay, -22.0, 0.0), (0.0, 1.0, 0.0), r_gear, 16.0),
    )
    shaft_lay = _fuse(
        oc,
        shaft_lay,
        _make_cylinder(oc, (x_lay, 6.0, 0.0), (0.0, 1.0, 0.0), r_pinion, 16.0),
    )

    # shaft_output
    shaft_output = _make_cylinder(
        oc, (x_out, -y_outer + 1.0, 0.0), (0.0, 1.0, 0.0), r_journal, 2.0 * y_outer + 27.0
    )
    shaft_output = _fuse(
        oc,
        shaft_output,
        _make_cylinder(oc, (x_out, 6.0, 0.0), (0.0, 1.0, 0.0), r_gear, 16.0),
    )
    shaft_output = _fuse(
        oc,
        shaft_output,
        _make_cylinder(oc, (x_out, -27.5, 0.0), (0.0, 1.0, 0.0), 14.5, 6.0),
    )

    # --- 6, 7. Bearing preload spacer rings seated flush on front face y = y_outer ---
    def _build_spacer(sx: float) -> Any:
        ring = _make_cylinder(oc, (sx, y_outer, 0.0), (0.0, 1.0, 0.0), 16.0, 4.0)
        bore = _make_cylinder(oc, (sx, y_outer - 1.0, 0.0), (0.0, 1.0, 0.0), 12.2, 6.0)
        return _cut(oc, ring, bore)

    spacer_input = _build_spacer(x_in)
    spacer_output = _build_spacer(x_out)

    # --- 8, 9. Bolted front end caps seated flush on y = y_outer, housing spacers ---
    def _build_end_cap(sx: float) -> Any:
        cap = _make_cylinder(oc, (sx, y_outer, 0.0), (0.0, 1.0, 0.0), 22.0, 8.0)
        # Central shaft pass-through bore
        cap = _cut(
            oc,
            cap,
            _make_cylinder(oc, (sx, y_outer - 1.0, 0.0), (0.0, 1.0, 0.0), 12.7, 10.0),
        )
        # Internal preload spacer counterbore (0.5 mm radial & axial clearance)
        cap = _cut(
            oc,
            cap,
            _make_cylinder(oc, (sx, y_outer - 1.0, 0.0), (0.0, 1.0, 0.0), 16.5, 5.5),
        )
        # 4 mounting holes at 45/135/225/315 deg (clear of z=0 split line)
        for i in range(4):
            ang = math.radians(45.0 + i * 90.0)
            bx = sx + 19.25 * math.cos(ang)
            bz = 19.25 * math.sin(ang)
            hole = _make_cylinder(oc, (bx, y_outer - 1.0, bz), (0.0, 1.0, 0.0), 1.75, 10.0)
            cap = _cut(oc, cap, hole)
        return cap

    cap_front_in = _build_end_cap(x_in)
    cap_front_out = _build_end_cap(x_out)

    # --- 10. Top inspection hatch cover seated flush on z = z_outer ---
    cover = _make_box(oc, (-40.0, -22.5, z_outer), (40.0, 22.5, z_outer + 5.0))
    cover = _cut(
        oc,
        cover,
        _make_box(oc, (-24.0, -10.0, z_outer + 3.0), (24.0, 10.0, z_outer + 6.0)),
    )
    for bx in (-35.0, 35.0):
        for by in (-18.5, 18.5):
            hole = _make_cylinder(oc, (bx, by, z_outer - 1.0), (0.0, 0.0, 1.0), 2.25, 7.0)
            cover = _cut(oc, cover, hole)

    shapes_and_mats: list[tuple[str, Any, str]] = [
        ("housing_lower", lower, "machined_aluminum"),
        ("housing_upper", upper, "machined_aluminum"),
        ("shaft_input", shaft_input, "hardened_steel"),
        ("shaft_lay", shaft_lay, "hardened_steel"),
        ("shaft_output", shaft_output, "hardened_steel"),
        ("spacer_input", spacer_input, "machined_brass"),
        ("spacer_output", spacer_output, "machined_brass"),
        ("cap_front_in", cap_front_in, "anodized_slate"),
        ("cap_front_out", cap_front_out, "anodized_slate"),
        ("cover_inspection", cover, "anodized_titanium"),
    ]

    parts: dict[str, dict[str, Any]] = {}
    for name, shp, mat in shapes_and_mats:
        parts[name] = _export_part_step(
            oc, shp, out_path / f"{name}.step", material=mat, part_name=name
        )

    sequence_steps = [
        {
            "parts": ("shaft_output",),
            "moving": "shaft_output",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Drop output shaft into lower bearing saddles along -Z",
        },
        {
            "parts": ("shaft_input",),
            "moving": "shaft_input",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Drop input shaft into lower bearing saddles along -Z",
        },
        {
            "parts": ("shaft_lay",),
            "moving": "shaft_lay",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Drop layshaft into lower bearing saddles along -Z",
        },
        {
            "parts": ("housing_upper",),
            "moving": "housing_upper",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Seat upper split housing onto split plane along -Z",
        },
        {
            "parts": ("spacer_output",),
            "moving": "spacer_output",
            "outward": [0.0, 1.0, 0.0],
            "direction": [0.0, -1.0, 0.0],
            "travel_mm": 80.0,
            "note": "Slide output brass preload spacer onto shaft along -Y",
        },
        {
            "parts": ("spacer_input",),
            "moving": "spacer_input",
            "outward": [0.0, 1.0, 0.0],
            "direction": [0.0, -1.0, 0.0],
            "travel_mm": 80.0,
            "note": "Slide input brass preload spacer onto shaft along -Y",
        },
        {
            "parts": ("cap_front_out",),
            "moving": "cap_front_out",
            "outward": [0.0, 1.0, 0.0],
            "direction": [0.0, -1.0, 0.0],
            "travel_mm": 80.0,
            "note": "Seat output front end cap along -Y",
        },
        {
            "parts": ("cap_front_in",),
            "moving": "cap_front_in",
            "outward": [0.0, 1.0, 0.0],
            "direction": [0.0, -1.0, 0.0],
            "travel_mm": 80.0,
            "note": "Seat input front end cap along -Y",
        },
        {
            "parts": ("cover_inspection",),
            "moving": "cover_inspection",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 60.0,
            "note": "Seat top inspection cover along -Z",
        },
    ]

    stage1_clearance = (x_lay - x_in) - (r_pinion + r_gear)
    stage2_clearance = (x_out - x_lay) - (r_pinion + r_gear)
    min_gear_clearance = min(stage1_clearance, stage2_clearance)
    expected_static_passed = bool(
        min_gear_clearance > 0.0 and c_bore > 0.0 and col == 0.0
    )

    return {
        "name": "compound_gearbox",
        "out_dir": out_path,
        "parts": parts,
        "materials": {k: v["material"] for k, v in parts.items()},
        "sequence_steps": sequence_steps,
        "coaxial_specs": [
            {
                "name": f"{label}_bearing_saddle",
                "outer_part": "housing_lower",
                "inner_part": label,
                "axis_origin_mm": [sx, 0.0, 0.0],
                "axis_dir": [0.0, 1.0, 0.0],
                "bore_id_mm": 2.0 * r_bore,
                "shaft_od_mm": 2.0 * r_journal,
                "radial_clearance_mm": c_bore,
            }
            for label, sx in (
                ("shaft_input", x_in),
                ("shaft_lay", x_lay),
                ("shaft_output", x_out),
            )
        ],
        "params": {
            "shaft_center_offset_mm": float(shaft_center_offset_mm),
            "wall_thickness_mm": t_wall,
            "bore_clearance_mm": c_bore,
            "collision_mm": col,
        },
        "ground_truth": {
            "expected_passed": expected_static_passed,
            "expected_static_passed": expected_static_passed,
            "expected_sequence_passed": expected_static_passed,
            "shaft_center_distance_mm": float(cd),
            "stage1_gear_clearance_mm": float(stage1_clearance),
            "stage2_gear_clearance_mm": float(stage2_clearance),
            "min_gear_clearance_mm": float(min_gear_clearance),
            "bore_clearance_mm": c_bore,
            "wall_thickness_mm": t_wall,
            "collision_mm": col,
            "colliding_pair": (
                ["shaft_lay", "shaft_output"] if stage2_clearance < 0.0 else (
                    ["shaft_input", "shaft_lay"] if stage1_clearance < 0.0 else None
                )
            ),
        },
    }


# ---------------------------------------------------------------------------
# 3. Tight-Slide Benchmark, Anti-Tunneling & 20-Micron Macro Fixture (2 parts)
# ---------------------------------------------------------------------------


def build_tight_slide_fixture(
    out_dir: str | Path,
    *,
    radial_clearance_mm: float = 0.20,
    travel_mm: float = 80.0,
    insert_thin_tab: bool = False,
    tab_thickness_mm: float = 0.4,
    tab_z_mm: float = 47.3,
    world_offset_x_mm: float = 0.0,
    interference_mm: float = 0.0,
) -> dict[str, Any]:
    """Build a 2-part precision stepped cylindrical guide & shaft benchmark fixture.

    Designed to power three showcase benchmarks from a single geometry family:
    1. **400:1 tight slide vs. Conservative Advancement**:
       ``radial_clearance_mm = 0.20``, ``travel_mm = 80.0`` (``R_bore = 10.0 mm``,
       guide land ``R = 9.80 mm`` sliding ``80.0 mm`` along ``+Z``).
    2. **Anti-tunneling continuous swept prism**:
       ``insert_thin_tab = True`` fuses a ``0.4 mm`` radial clip inside the bore
       at ``z in [47.3, 47.7]``. The ``1.0 mm`` guide land (``z_nose = 1.0 mm``)
       hits the clip at exact ``failure_t = tab_z_mm - 1.0 = 46.3 mm`` with a
       ``1.4 mm`` collision window ``[46.3, 47.7]`` that fixed steps of
       ``2, 4, 5, 8, 10 mm`` tunnel straight past.
    3. **20-micron flush vs. interference macro test at ``x = 1,000 mm``**:
       The shaft's exterior stepped flange (``R = 16.0 mm``) mates flush against
       the sleeve's front face (``R in [10.0, 17.0]``) at ``z = travel_mm`` when
       ``interference_mm = 0.0`` (exact ``0.000 mm`` mate -> PASS) and overlaps
       by exact analytical volume ``pi * (16^2 - 10^2) * interference_mm`` when
       ``interference_mm > 0.0`` (``9.8018 mm^3`` at ``20 um`` -> FAIL).
    """
    r_bore = 10.0
    c_rad = float(radial_clearance_mm)
    travel = float(travel_mm)
    interf = float(interference_mm)
    offset_x = float(world_offset_x_mm)
    land_len = 1.0

    if travel <= 15.0:
        raise ValueError(f"travel_mm={travel} must be > 15.0 mm")
    if r_bore - c_rad <= 5.5:
        raise ValueError(
            f"radial_clearance_mm={c_rad} yields guide land radius <= stem radius 5.0 mm"
        )
    if interf < 0.0 or interf >= 5.0:
        raise ValueError(f"interference_mm={interf} must lie in [0.0, 5.0)")
    if insert_thin_tab:
        if tab_thickness_mm <= 0.0:
            raise ValueError(f"tab_thickness_mm must be > 0, got {tab_thickness_mm}")
        if not (land_len + 1.0 <= tab_z_mm <= travel - tab_thickness_mm - 1.0):
            raise ValueError(
                f"tab_z_mm={tab_z_mm} must lie in [{land_len + 1.0}, "
                f"{travel - tab_thickness_mm - 1.0:.2f}]"
            )

    oc = _occt()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. guide_sleeve (open-ended precision flanged barrel, ID=20 mm, L=travel_mm)
    sleeve_profile = [
        (r_bore, 0.0),
        (27.2, 0.0),
        (28.0, 0.8),
        (28.0, 9.2),
        (27.2, 10.0),
        (17.0, 10.0),
        (17.0, travel),
        (r_bore, travel),
    ]
    sleeve = _revolve_profile_z(oc, sleeve_profile)
    sleeve = _cut_bolt_circle_z(
        oc,
        sleeve,
        count=4,
        bcd_mm=46.0,
        hole_dia_mm=5.5,
        z_start_mm=-1.0,
        z_end_mm=11.0,
        start_angle_deg=45.0,
    )

    if insert_thin_tab:
        # Embed cleanly inside barrel wall (outer corners sqrt(3^2+14^2)=14.32 < 17.0);
        # inner face y=7.0 clears R_stem=5.0 by 2.0 mm and blocks R_land=9.8 by 2.8 mm.
        tab = _make_box(
            oc,
            (-3.0, 7.0, float(tab_z_mm)),
            (3.0, 14.0, float(tab_z_mm) + float(tab_thickness_mm)),
        )
        sleeve = _fuse(oc, sleeve, tab)

    sleeve = _translate(oc, sleeve, (offset_x, 0.0, 0.0))

    # 2. slide_shaft (stepped precision guide land + slender stem + flush flange + knob)
    dz = -interf
    r_land = r_bore - c_rad
    shaft = _make_cylinder(oc, (0.0, 0.0, dz), (0.0, 0.0, 1.0), r_land, land_len)
    shaft = _fuse(
        oc,
        shaft,
        _make_cylinder(oc, (0.0, 0.0, 0.5 + dz), (0.0, 0.0, 1.0), 5.0, travel + 0.5),
    )
    # Front stepped mating flange (R=16.0 strictly inside sleeve OD R=17.0)
    shaft = _fuse(
        oc,
        shaft,
        _make_cylinder(oc, (0.0, 0.0, travel + dz), (0.0, 0.0, 1.0), 16.0, 10.0),
    )
    # Front pull-gage grip boss
    shaft = _fuse(
        oc,
        shaft,
        _make_cylinder(oc, (0.0, 0.0, travel + 9.0 + dz), (0.0, 0.0, 1.0), 11.0, 9.0),
    )
    shaft = _translate(oc, shaft, (offset_x, 0.0, 0.0))

    parts = {
        "guide_sleeve": _export_part_step(
            oc,
            sleeve,
            out_path / "guide_sleeve.step",
            material="machined_aluminum",
            part_name="guide_sleeve",
        ),
        "slide_shaft": _export_part_step(
            oc,
            shaft,
            out_path / "slide_shaft.step",
            material="hardened_steel",
            part_name="slide_shaft",
        ),
    }

    shaft_nose_z = land_len + dz
    expected_failure_t = float(tab_z_mm - shaft_nose_z) if insert_thin_tab else None
    expected_window = (
        [float(tab_z_mm - shaft_nose_z), float(tab_z_mm + tab_thickness_mm - dz)]
        if insert_thin_tab
        else None
    )
    expected_overlap_vol = (
        float(math.pi * (16.0**2 - r_bore**2) * interf) if interf > 0.0 else 0.0
    )
    expected_static_passed = bool(interf <= 0.0 and c_rad > 0.0)
    expected_sequence_passed = bool(expected_static_passed and not insert_thin_tab)

    return {
        "name": "tight_slide_fixture",
        "out_dir": out_path,
        "parts": parts,
        "materials": {k: v["material"] for k, v in parts.items()},
        "sequence_steps": [
            {
                "parts": ("slide_shaft",),
                "moving": "slide_shaft",
                "outward": [0.0, 0.0, 1.0],
                "direction": [0.0, 0.0, -1.0],
                "travel_mm": travel,
                "note": (
                    f"Insert stepped guide shaft along -Z (withdraw along +Z) through "
                    f"{c_rad:.2f} mm radial clearance over {travel:.1f} mm"
                ),
            }
        ],
        "coaxial_specs": [
            {
                "name": "precision_guide_bore",
                "outer_part": "guide_sleeve",
                "inner_part": "slide_shaft",
                "axis_origin_mm": [offset_x, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "bore_id_mm": 2.0 * r_bore,
                "shaft_od_mm": 2.0 * r_land,
                "radial_clearance_mm": c_rad,
                "z_range_mm": [0.0, travel],
            }
        ],
        "params": {
            "radial_clearance_mm": c_rad,
            "travel_mm": travel,
            "insert_thin_tab": bool(insert_thin_tab),
            "tab_thickness_mm": float(tab_thickness_mm),
            "tab_z_mm": float(tab_z_mm),
            "world_offset_x_mm": offset_x,
            "interference_mm": interf,
        },
        "ground_truth": {
            "expected_passed": expected_sequence_passed,
            "expected_static_passed": expected_static_passed,
            "expected_sequence_passed": expected_sequence_passed,
            "radial_clearance_mm": c_rad,
            "travel_mm": travel,
            "aspect_ratio": float(travel / c_rad) if c_rad > 0.0 else math.inf,
            "world_offset_x_mm": offset_x,
            "interference_mm": interf,
            "expected_overlap_volume_mm3": expected_overlap_vol,
            "insert_thin_tab": bool(insert_thin_tab),
            "tab_thickness_mm": float(tab_thickness_mm) if insert_thin_tab else None,
            "tab_z_mm": float(tab_z_mm) if insert_thin_tab else None,
            "shaft_nose_z_mm": float(shaft_nose_z),
            "expected_failure_t_mm": expected_failure_t,
            "expected_collision_window_mm": expected_window,
        },
    }


# ---------------------------------------------------------------------------
# 4. CNC Machined Ribbed Gimbal / Aerospace DFM Wall-Thickness Housing
# ---------------------------------------------------------------------------


def build_ribbed_dfm_housing(
    out_dir: str | Path,
    *,
    thin_rib_mm: float = 1.1,
    flange_mm: float = 6.0,
    outer_wall_mm: float = 3.5,
    u_channel_gap_mm: float = 1.8,
) -> dict[str, Any]:
    """Build a CNC ribbed gimbal housing with calibrated DFM wall-thickness zones.

    Calibrated thickness features:
    - Base mounting flange:   ``flange_mm`` (default ``6.0 mm``) with 4x M6 corner holes.
    - Outer structural walls: ``outer_wall_mm`` (default ``3.5 mm``) around CNC pockets.
    - Thin structural rib:    ``thin_rib_mm`` (default ``1.1 mm``) separating Pocket A & B.
    - Cylindrical bearing boss: exact ``2.2 mm`` radial wall (``R_in=8.0``, ``R_out=10.2``).
    - Deep U-shaped channel:  ``u_channel_gap_mm`` (default ``1.8 mm``) empty air gap
      between two exact ``4.0 mm`` walls (``x in [32.2, 36.2]`` and ``[38.0, 42.0]``),
      designed to catch naive raycasters that fail to reject empty air gaps via
      midpoint inside-solid winding verification.
    """
    t_rib = float(thin_rib_mm)
    t_flange = float(flange_mm)
    t_outer = float(outer_wall_mm)
    u_gap = float(u_channel_gap_mm)
    u_wall = 4.0
    boss_r_in = 8.0
    boss_r_out = 10.2
    boss_wall = boss_r_out - boss_r_in  # 2.2 mm

    if not (0.4 <= t_rib <= 6.0):
        raise ValueError(f"thin_rib_mm={t_rib} must lie in [0.4, 6.0]")
    if t_flange < 1.5:
        raise ValueError(f"flange_mm={t_flange} must be >= 1.5")
    if not (1.0 <= t_outer <= 8.0):
        raise ValueError(f"outer_wall_mm={t_outer} must lie in [1.0, 8.0]")
    if not (0.4 <= u_gap <= 8.0):
        raise ValueError(f"u_channel_gap_mm={u_gap} must lie in [0.4, 8.0]")

    oc = _occt()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    h_body = 34.0
    h_total = t_flange + h_body  # 40.0 mm at default flange_mm=6.0
    x_rib = -16.0
    x_boss = 8.0

    # U-channel walls anchored inside symmetric [-42, +42] housing envelope:
    #   Wall 2 (outer): [38.0, 42.0]  (4.0 mm)
    #   Air gap:        [38.0 - u_gap, 38.0]  (u_gap mm)
    #   Wall 1 (inner): [34.0 - u_gap, 38.0 - u_gap]  (4.0 mm)
    x_u2_hi = 42.0
    x_u2_lo = x_u2_hi - u_wall
    x_u1_hi = x_u2_lo - u_gap
    x_u1_lo = x_u1_hi - u_wall

    # 1. Base flange (120 x 90 x flange_mm)
    shape = _make_box(oc, (-60.0, -45.0, 0.0), (60.0, 45.0, t_flange))

    # 2. Main body block + separate U-channel outer wall (clean 1 mm embed into flange,
    #    naturally creating the deep U-channel air gap with zero coplanar faces!)
    main_body = _make_box(oc, (-42.0, -30.0, t_flange - 1.0), (x_u1_hi, 30.0, h_total))
    u_outer_wall = _make_box(oc, (x_u2_lo, -30.0, t_flange - 1.0), (x_u2_hi, 30.0, h_total))
    shape = _fuse(oc, shape, main_body)
    shape = _fuse(oc, shape, u_outer_wall)

    # 3. Pocket A (left pocket) & Pocket B (center pocket), leaving thin_rib_mm web
    y_in = 30.0 - t_outer
    pocket_a = _make_box(
        oc,
        (-42.0 + t_outer, -y_in, t_flange),
        (x_rib - 0.5 * t_rib, y_in, h_total + 2.0),
    )
    pocket_b = _make_box(
        oc,
        (x_rib + 0.5 * t_rib, -y_in, t_flange),
        (x_u1_lo, y_in, h_total + 2.0),
    )
    shape = _cut(oc, shape, pocket_a)
    shape = _cut(oc, shape, pocket_b)

    # 4. Cylindrical bearing boss rising 4 mm above housing rim (exact 2.2 mm radial wall)
    boss_outer = _make_cylinder(
        oc,
        (x_boss, 0.0, t_flange - 2.0),
        (0.0, 0.0, 1.0),
        boss_r_out,
        h_body + 6.0,
    )
    shape = _fuse(oc, shape, boss_outer)
    boss_bore = _make_cylinder(
        oc,
        (x_boss, 0.0, -1.0),
        (0.0, 0.0, 1.0),
        boss_r_in,
        h_total + 6.0,
    )
    shape = _cut(oc, shape, boss_bore)

    # 5. Four corner M6 mounting bolt holes in base flange
    for bx in (-51.0, 51.0):
        for by in (-36.0, 36.0):
            hole = _make_cylinder(
                oc, (bx, by, -1.0), (0.0, 0.0, 1.0), 3.3, t_flange + 2.0
            )
            shape = _cut(oc, shape, hole)

    step_path = out_path / "ribbed_dfm_housing.step"
    part_meta = _export_part_step(
        oc,
        shape,
        step_path,
        material="machined_aluminum",
        part_name="ribbed_dfm_housing",
    )

    z_mid = t_flange + 0.5 * h_body
    min_wall = min(t_rib, boss_wall, t_outer, u_wall, t_flange)

    return {
        "name": "ribbed_dfm_housing",
        "out_dir": out_path,
        "step_path": step_path,
        "parts": {"ribbed_dfm_housing": part_meta},
        "materials": {"ribbed_dfm_housing": "machined_aluminum"},
        "sequence_steps": [],
        "params": {
            "thin_rib_mm": t_rib,
            "flange_mm": t_flange,
            "outer_wall_mm": t_outer,
            "u_channel_gap_mm": u_gap,
        },
        "ground_truth": {
            "expected_passed": bool(min_wall >= 1.5),
            "thin_rib_mm": t_rib,
            "bearing_boss_wall_mm": float(boss_wall),
            "outer_wall_mm": t_outer,
            "u_channel_wall_mm": u_wall,
            "u_channel_gap_mm": u_gap,
            "flange_mm": t_flange,
            "expected_min_wall_mm": float(min_wall),
            "probe_zones": {
                "thin_rib": {
                    "point_mm": [x_rib + 0.5 * t_rib, 0.0, z_mid],
                    "outward_normal": [1.0, 0.0, 0.0],
                    "expected_thickness_mm": t_rib,
                },
                "bearing_boss": {
                    "point_mm": [x_boss + boss_r_out, 0.0, z_mid],
                    "outward_normal": [1.0, 0.0, 0.0],
                    "expected_thickness_mm": float(boss_wall),
                },
                "outer_wall_neg_x": {
                    "point_mm": [-42.0, 0.0, z_mid],
                    "outward_normal": [-1.0, 0.0, 0.0],
                    "expected_thickness_mm": t_outer,
                },
                "outer_wall_pos_y": {
                    "point_mm": [0.0, 30.0, z_mid],
                    "outward_normal": [0.0, 1.0, 0.0],
                    "expected_thickness_mm": t_outer,
                },
                "u_channel_inner_wall_gap_face": {
                    "point_mm": [x_u1_hi, 0.0, z_mid],
                    "outward_normal": [1.0, 0.0, 0.0],
                    "expected_thickness_mm": u_wall,
                    "decoy_air_gap_mm": u_gap,
                },
                "u_channel_outer_wall_gap_face": {
                    "point_mm": [x_u2_lo, 0.0, z_mid],
                    "outward_normal": [-1.0, 0.0, 0.0],
                    "expected_thickness_mm": u_wall,
                    "decoy_air_gap_mm": u_gap,
                },
                "base_flange": {
                    "point_mm": [0.0, -38.0, t_flange],
                    "outward_normal": [0.0, 0.0, 1.0],
                    "expected_thickness_mm": t_flange,
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# Batch Builder & CLI
# ---------------------------------------------------------------------------


def build_all_fixtures(
    out_dir: str | Path,
    *,
    include_variants: bool = True,
) -> dict[str, Any]:
    """Generate all showcase CAD fixtures and write ``manifest.json``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    fixtures: dict[str, dict[str, Any]] = {
        "qdd_actuator": build_qdd_actuator(root / "qdd_actuator"),
        "compound_gearbox": build_compound_gearbox(root / "compound_gearbox"),
        "tight_slide_fixture": build_tight_slide_fixture(root / "tight_slide_fixture"),
        "ribbed_dfm_housing": build_ribbed_dfm_housing(root / "ribbed_dfm_housing"),
    }

    if include_variants:
        fixtures["qdd_actuator_thin_tab"] = build_qdd_actuator(
            root / "qdd_actuator_thin_tab",
            insert_thin_tab=True,
            tab_thickness_mm=0.5,
            tab_z_mm=24.0,
        )
        fixtures["compound_gearbox_collision"] = build_compound_gearbox(
            root / "compound_gearbox_collision",
            collision_mm=1.0,
        )
        fixtures["tight_slide_thin_tab"] = build_tight_slide_fixture(
            root / "tight_slide_thin_tab",
            insert_thin_tab=True,
            tab_thickness_mm=0.4,
            tab_z_mm=47.3,
        )
        fixtures["tight_slide_1000mm_flush"] = build_tight_slide_fixture(
            root / "tight_slide_1000mm_flush",
            world_offset_x_mm=1000.0,
            interference_mm=0.0,
        )
        fixtures["tight_slide_1000mm_20um"] = build_tight_slide_fixture(
            root / "tight_slide_1000mm_20um",
            world_offset_x_mm=1000.0,
            interference_mm=0.020,
        )

    manifest = {
        "schema_version": 1,
        "occt_backend": _occt()._backend,
        "out_dir": root,
        "fixtures": fixtures,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_path"] = manifest_path
    return manifest


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m examples.fixtures_cad",
        description="Build parametric OpenCASCADE showcase CAD fixtures for runout.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/fixtures_cad"),
        help="Output directory for generated STEP files and manifest.json.",
    )
    parser.add_argument(
        "--fixture",
        choices=("all", "qdd", "gearbox", "slide", "dfm"),
        default="all",
        help="Which fixture(s) to generate (default: all).",
    )
    parser.add_argument(
        "--no-variants",
        action="store_true",
        help="Skip extra showcase variants when --fixture all is selected.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fixture == "all":
        res = build_all_fixtures(out_dir, include_variants=not args.no_variants)
        print(
            f"Built {len(res['fixtures'])} fixture sets using {res['occt_backend']} -> "
            f"{res['manifest_path']}"
        )
        return 0

    builders = {
        "qdd": build_qdd_actuator,
        "gearbox": build_compound_gearbox,
        "slide": build_tight_slide_fixture,
        "dfm": build_ribbed_dfm_housing,
    }
    res = builders[args.fixture](out_dir)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(res, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    print(f"Built {res['name']} ({len(res['parts'])} parts) -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
