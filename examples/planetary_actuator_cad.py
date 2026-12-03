"""Intricate 9-part CNC robotic planetary actuator CAD generator for ``runout``.

Apache-2.0 — 100% self-contained procedural OpenCASCADE B-Rep assembly built directly
with ``nanocct`` (8.0.2+, falling back to ``OCP``).

Gear Kinematics (``m = 1.5 mm``, exact 3-fold symmetry, ``0.000 mm^3`` interference)
------------------------------------------------------------------------------------
- Sun gear:     ``Z_s = 18``, ``R_pitch = 13.50 mm``, ``R_tip = 14.85 mm``, ``R_root = 11.85 mm``
- 3 Planets:    ``Z_p = 15``, ``R_pitch = 11.25 mm``, ``R_tip = 12.60 mm``, ``R_root = 9.60 mm``
                placed at ``C = 24.75 mm``, ``phi in {0, 120, 240} deg``
- Internal Ring:``Z_r = 48``, ``R_pitch = 36.00 mm``, ``R_tip = 34.65 mm``, ``R_root = 37.65 mm``
- Exact mesh identities: ``Z_s + 2*Z_p = 48 = Z_r`` and ``(Z_s + Z_r) / 3 = 22``.

Parts (coaxial on ``Z``)
------------------------
1. ``ring_housing`` (``anodized_slate``, ``z in [0.0, 60.0]``)
2. ``brass_thrust_ring`` (``machined_brass``, ``z in [4.0, 6.8]``)
3. ``planet_carrier`` (``anodized_titanium``, ``z in [0.5, 30.0]``)
4. ``planet_gear_1``, ``planet_gear_2``, ``planet_gear_3`` (``hardened_steel``, ``z in [11.0, 29.0]``)
5. ``sun_gear_shaft`` (``machined_aluminum``, ``z in [11.0, 75.0]``)
6. ``front_cover`` (``anodized_cobalt``, ``z in [60.0, 68.0]``)
7. Optional ``retaining_clip`` (``crimson_collision``, ``z in [tab_z_mm, tab_z_mm + tab_thickness_mm]``)

CLI
---
``python -m examples.planetary_actuator_cad --out <dir>``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.fixtures_cad import (
    _cut,
    _cut_bolt_circle_z,
    _export_part_step,
    _fuse,
    _json_default,
    _make_box,
    _make_cylinder,
    _occt,
    _revolve_profile_z,
    _rotate,
    _shape_volume_and_centroid,
    _translate,
)

# ---------------------------------------------------------------------------
# Planetary Gearset Constants (m = 1.5 mm, Z_s=18, Z_p=15, Z_r=48)
# ---------------------------------------------------------------------------

MODULE_MM: float = 1.5
Z_SUN: int = 18
Z_PLANET: int = 15
Z_RING: int = 48

R_PITCH_SUN: float = 0.5 * MODULE_MM * Z_SUN        # 13.50 mm
R_PITCH_PLANET: float = 0.5 * MODULE_MM * Z_PLANET  # 11.25 mm
R_PITCH_RING: float = 0.5 * MODULE_MM * Z_RING      # 36.00 mm
CENTER_DIST_MM: float = R_PITCH_SUN + R_PITCH_PLANET  # 24.75 mm

ADDENDUM_MM: float = 0.90 * MODULE_MM   # 1.35 mm
DEDENDUM_MM: float = 1.10 * MODULE_MM   # 1.65 mm (0.30 mm radial tip-to-root clearance)

R_TIP_SUN: float = R_PITCH_SUN + ADDENDUM_MM        # 14.85 mm
R_ROOT_SUN: float = R_PITCH_SUN - DEDENDUM_MM       # 11.85 mm
R_TIP_PLANET: float = R_PITCH_PLANET + ADDENDUM_MM  # 12.60 mm
R_ROOT_PLANET: float = R_PITCH_PLANET - DEDENDUM_MM # 9.60 mm
R_TIP_RING: float = R_PITCH_RING - ADDENDUM_MM      # 34.65 mm
R_ROOT_RING: float = R_PITCH_RING + DEDENDUM_MM     # 37.65 mm

PLANET_ANGLES_DEG: tuple[float, float, float] = (0.0, 120.0, 240.0)
CLIP_ANGLE_DEG: float = 60.0
SUN_FLANGE_Z0_MM: float = 30.5
SUN_FLANGE_Z1_MM: float = 31.5
SUN_FLANGE_RADIUS_MM: float = 17.5


# ---------------------------------------------------------------------------
# OCCT 8.0.2 Polygon Prism & Gear/Carrier Profile Builders
# ---------------------------------------------------------------------------


def _extrude_polygon_z(
    oc: SimpleNamespace,
    pts_xy: list[tuple[float, float]],
    z_start_mm: float,
    z_end_mm: float,
) -> Any:
    """Extrude a closed 2D ``(x, y)`` polygon along ``+Z`` into a watertight solid."""
    z0 = float(z_start_mm)
    z1 = float(z_end_mm)
    dz = z1 - z0
    if dz <= 0.0:
        raise ValueError(f"Extrusion requires z_end > z_start, got [{z0}, {z1}]")

    cleaned: list[tuple[float, float]] = []
    for x, y in pts_xy:
        xf, yf = float(x), float(y)
        if not cleaned or (
            abs(xf - cleaned[-1][0]) > 1.0e-9 or abs(yf - cleaned[-1][1]) > 1.0e-9
        ):
            cleaned.append((xf, yf))
    if (
        len(cleaned) >= 2
        and abs(cleaned[0][0] - cleaned[-1][0]) <= 1.0e-9
        and abs(cleaned[0][1] - cleaned[-1][1]) <= 1.0e-9
    ):
        cleaned.pop()
    if len(cleaned) < 3:
        raise ValueError("Extrusion polygon requires at least 3 distinct vertices")

    def _build(pts: list[tuple[float, float]]) -> Any:
        poly = oc.BRepBuilderAPI.BRepBuilderAPI_MakePolygon()
        for x, y in pts:
            poly.Add(oc.gp.gp_Pnt(x, y, z0))
        poly.Close()
        if not poly.IsDone():
            raise RuntimeError("BRepBuilderAPI_MakePolygon failed")
        mk_face = oc.BRepBuilderAPI.BRepBuilderAPI_MakeFace(poly.Wire(), True)
        mk_face.Build()
        if not mk_face.IsDone():
            raise RuntimeError("BRepBuilderAPI_MakeFace failed")
        # Strictly 2-argument call to avoid bool/copy overload ambiguity in OCCT 8.
        mk_prism = oc.BRepPrimAPI.BRepPrimAPI_MakePrism(
            mk_face.Face(),
            oc.gp.gp_Vec(0.0, 0.0, dz),
        )
        mk_prism.Build()
        if not mk_prism.IsDone():
            raise RuntimeError("BRepPrimAPI_MakePrism failed")
        return mk_prism.Shape()

    shape = _build(cleaned)
    vol, _ = _shape_volume_and_centroid(oc, shape)
    if vol < 0.0:
        shape = _build(list(reversed(cleaned)))
        vol, _ = _shape_volume_and_centroid(oc, shape)
    if vol <= 0.0:
        raise RuntimeError(f"Extruded solid has non-positive volume: {vol}")
    return shape


def _external_gear_polygon(
    n_teeth: int,
    r_root: float,
    r_pitch: float,
    r_tip: float,
    *,
    phase_deg: float = 0.0,
) -> list[tuple[float, float]]:
    """Build a strictly monotonic CCW trapezoidal-involute external gear contour.

    Tooth peaks are centered at ``phase_deg + k * (360 / n_teeth)``. Includes
    clean angular backlash (41% pitch thickness) and valley midpoints so root
    fillets stay circular with zero chord intrusion.
    """
    step = (2.0 * math.pi) / float(n_teeth)
    hp = 0.5 * step
    ha_root = 0.46 * hp
    ha_pitch = 0.41 * hp
    ha_tip = 0.24 * hp
    phase = math.radians(phase_deg)

    pts: list[tuple[float, float]] = []
    for k in range(n_teeth):
        c = phase + k * step
        spec = (
            (r_root, c - hp),
            (r_root, c - ha_root),
            (r_pitch, c - ha_pitch),
            (r_tip, c - ha_tip),
            (r_tip, c + ha_tip),
            (r_pitch, c + ha_pitch),
            (r_root, c + ha_root),
        )
        for rad, ang in spec:
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    return pts


def _internal_ring_space_polygon(
    n_teeth: int,
    r_tip: float,
    r_pitch: float,
    r_root: float,
    *,
    phase_deg: float = 0.0,
) -> list[tuple[float, float]]:
    """Build the 2D internal gear cavity contour (to be cut from the ring annulus).

    Valleys are centered at ``phase_deg + k * (360 / n_teeth)`` (receiving planet
    outer teeth at ``0, 120, 240 deg``); inward-pointing ring teeth sit centered
    at ``phase_deg + (k + 0.5) * (360 / n_teeth)``.
    """
    step = (2.0 * math.pi) / float(n_teeth)
    hp = 0.5 * step
    ha_root = 0.44 * hp
    ha_pitch = 0.39 * hp
    ha_tip = 0.24 * hp
    phase = math.radians(phase_deg)

    pts: list[tuple[float, float]] = []
    for k in range(n_teeth):
        cv = phase + k * step
        ct = cv + hp
        spec = (
            (r_root, cv),
            (r_root, ct - ha_root),
            (r_pitch, ct - ha_pitch),
            (r_tip, ct - ha_tip),
            (r_tip, ct + ha_tip),
            (r_pitch, ct + ha_pitch),
            (r_root, ct + ha_root),
        )
        for rad, ang in spec:
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    return pts


def _carrier_spider_polygon(
    center_dist: float = CENTER_DIST_MM,
    r_boss: float = 7.2,
    r_waist: float = 13.0,
) -> list[tuple[float, float]]:
    """Build a smooth, strictly CCW 3-lobe scalloped CNC planet-carrier contour."""
    pts: list[tuple[float, float]] = []
    n_boss_arc = 14
    n_waist_arc = 6

    for phi_deg in PLANET_ANGLES_DEG:
        phi = math.radians(phi_deg)
        cx = center_dist * math.cos(phi)
        cy = center_dist * math.sin(phi)
        # Outer rounded lobe around each planet pin (-78 deg to +78 deg local)
        for i in range(n_boss_arc + 1):
            a_loc = phi + math.radians(-78.0 + 156.0 * (i / float(n_boss_arc)))
            pts.append((cx + r_boss * math.cos(a_loc), cy + r_boss * math.sin(a_loc)))
        # Scalloped central waist arc bridging to the next lobe (+42 deg to +78 deg)
        for j in range(n_waist_arc + 1):
            a_w = phi + math.radians(42.0 + 36.0 * (j / float(n_waist_arc)))
            pts.append((r_waist * math.cos(a_w), r_waist * math.sin(a_w)))
    return pts


# ---------------------------------------------------------------------------
# Main Assembly Builder
# ---------------------------------------------------------------------------


def build_planetary_actuator(
    out_dir: str | Path,
    *,
    insert_thin_tab: bool = True,
    tab_thickness_mm: float = 0.45,
    tab_z_mm: float = 46.0,
) -> dict[str, Any]:
    """Build an 8-part (or 9-part with retaining clip) CNC planetary actuator.

    Parameters
    ----------
    out_dir:
        Destination directory where validated ``.step`` solids are written.
    insert_thin_tab:
        When ``True``, adds a razor-thin ``tab_thickness_mm`` radial snap-clip
        (``retaining_clip``) inside the upper pilot bore at ``phi = 60 deg``,
        ``z in [tab_z_mm, tab_z_mm + tab_thickness_mm]``. It clears all parts at
        ``t = 0`` and clears Steps 1-3, but catches ``sun_gear_shaft``'s ``1.0 mm``
        retention flange (``R = 17.5 mm``) over a narrow ``1.0 + tab_thickness_mm``
        window during ``+Z / -Z`` sweep.
    tab_thickness_mm:
        Axial thickness of ``retaining_clip`` in mm (default ``0.45 mm``).
    tab_z_mm:
        Lower Z coordinate of ``retaining_clip`` in mm (default ``46.0 mm``,
        valid in ``[32.5, 59.0 - tab_thickness_mm]``).
    """
    t_tab = float(tab_thickness_mm)
    z_tab = float(tab_z_mm)
    if t_tab <= 0.0:
        raise ValueError(f"tab_thickness_mm must be > 0, got {t_tab}")
    if insert_thin_tab and not (32.5 <= z_tab <= 59.0 - t_tab):
        raise ValueError(
            f"tab_z_mm={z_tab} must lie in [32.5, {59.0 - t_tab:.2f}] "
            "to remain clear at t=0 and block sun_gear_shaft sweep"
        )

    oc = _occt()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. ring_housing (z in [0, 60], OD=96 barrel, OD=110 flange, 12 cooling fins,
    #    48-tooth internal ring gear in z in [10.5, 29.5], pilot bore R=39.5)
    housing_profile = [
        (14.6, 0.0),
        (54.2, 0.0),
        (55.0, 0.8),
        (55.0, 5.2),
        (54.2, 6.0),
        (48.0, 6.0),
        (48.0, 59.2),
        (47.2, 60.0),
        (39.5, 60.0),
        (39.5, 4.0),
        (14.6, 4.0),
    ]
    housing = _revolve_profile_z(oc, housing_profile)

    # 48-tooth internal ring gear annulus embedded 2.5 mm into barrel (zero coplanar faces)
    ring_blank = _make_cylinder(oc, (0.0, 0.0, 10.5), (0.0, 0.0, 1.0), 42.0, 19.0)
    ring_cavity_pts = _internal_ring_space_polygon(
        Z_RING, R_TIP_RING, R_PITCH_RING, R_ROOT_RING, phase_deg=0.0
    )
    ring_cavity = _extrude_polygon_z(oc, ring_cavity_pts, 9.5, 30.5)
    ring_annulus = _cut(oc, ring_blank, ring_cavity)
    housing = _fuse(oc, housing, ring_annulus)

    # 12 external radial cooling fins centered between bolt holes (15, 45, ..., 345 deg)
    fin_template = _make_box(oc, (46.0, -1.6, 8.5), (51.2, 1.6, 56.5))
    for i in range(12):
        ang = math.radians(15.0 + i * 30.0)
        housing = _fuse(oc, housing, _rotate(oc, fin_template, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), ang))

    # 6x M5 rear mounting flange holes (BCD 102 mm) & 6x M4 front tapped holes (BCD 87.5 mm)
    housing = _cut_bolt_circle_z(
        oc, housing, count=6, bcd_mm=102.0, hole_dia_mm=5.5,
        z_start_mm=-1.0, z_end_mm=7.0, start_angle_deg=30.0,
    )
    housing = _cut_bolt_circle_z(
        oc, housing, count=6, bcd_mm=87.5, hole_dia_mm=4.4,
        z_start_mm=50.0, z_end_mm=61.0, start_angle_deg=30.0,
    )

    # 2. brass_thrust_ring (z in [4.0, 6.8], R in [14.8, 33.8], 11 mm oil-gallery slot at 60 deg
    #    so it passes the 5 mm wide retaining clip cleanly while seated flush on z=4.0)
    thrust_profile = [
        (14.8, 4.3),
        (15.1, 4.0),
        (33.5, 4.0),
        (33.8, 4.3),
        (33.8, 6.5),
        (33.5, 6.8),
        (15.1, 6.8),
        (14.8, 6.5),
    ]
    brass_ring = _revolve_profile_z(oc, thrust_profile)
    oil_slot = _make_box(oc, (12.0, -5.5, 3.0), (36.0, 5.5, 7.8))
    oil_slot = _rotate(oc, oil_slot, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.radians(CLIP_ANGLE_DEG))
    brass_ring = _cut(oc, brass_ring, oil_slot)

    # 3. planet_carrier (3-lobe scalloped CNC titanium spider + rear hub + 3 hardened pins)
    carrier = _extrude_polygon_z(oc, _carrier_spider_polygon(), 7.0, 10.4)
    rear_hub_profile = [
        (5.8, 0.5),
        (13.0, 0.5),
        (13.6, 1.1),
        (13.6, 9.6),
        (5.8, 9.6),
    ]
    carrier = _fuse(oc, carrier, _revolve_profile_z(oc, rear_hub_profile))
    for phi_deg in PLANET_ANGLES_DEG:
        phi = math.radians(phi_deg)
        px = CENTER_DIST_MM * math.cos(phi)
        py = CENTER_DIST_MM * math.sin(phi)
        pin = _make_cylinder(oc, (px, py, 8.5), (0.0, 0.0, 1.0), 4.6, 21.5)  # z in [8.5, 30.0]
        carrier = _fuse(oc, carrier, pin)
    carrier = _cut(oc, carrier, _make_cylinder(oc, (0.0, 0.0, -0.5), (0.0, 0.0, 1.0), 5.0, 12.0))

    # 4. planet_gear_1..3 (15-tooth hardened steel gears, z in [11.0, 29.0], R_bore=4.8, recessed webs)
    planet_shapes: list[tuple[str, Any]] = []
    top_recess_cut = _revolve_profile_z(oc, [(6.2, 27.2), (8.4, 27.2), (8.4, 30.0), (6.2, 30.0)])
    bot_recess_cut = _revolve_profile_z(oc, [(6.2, 10.0), (8.4, 10.0), (8.4, 12.8), (6.2, 12.8)])
    for idx, phi_deg in enumerate(PLANET_ANGLES_DEG, start=1):
        # Tooth centered at phi_deg faces Ring valley; opposite (phi_deg + 180) is a valley facing Sun!
        pts_p = _external_gear_polygon(
            Z_PLANET, R_ROOT_PLANET, R_PITCH_PLANET, R_TIP_PLANET, phase_deg=phi_deg
        )
        pg = _extrude_polygon_z(oc, pts_p, 11.0, 29.0)
        pg = _cut(oc, pg, _make_cylinder(oc, (0.0, 0.0, 10.0), (0.0, 0.0, 1.0), 4.8, 20.0))
        pg = _cut(oc, pg, top_recess_cut)
        pg = _cut(oc, pg, bot_recess_cut)
        phi = math.radians(phi_deg)
        pg = _translate(oc, pg, (CENTER_DIST_MM * math.cos(phi), CENTER_DIST_MM * math.sin(phi), 0.0))
        planet_shapes.append((f"planet_gear_{idx}", pg))

    # 5. sun_gear_shaft (18-tooth sun gear z in [11, 29] + stepped hollow shaft z in [12, 75]
    #    + razor-clean 1.0 mm retention flange R=17.5 at z in [30.5, 31.5] + drive keyway flat)
    sun_pts = _external_gear_polygon(
        Z_SUN, R_ROOT_SUN, R_PITCH_SUN, R_TIP_SUN, phase_deg=0.0
    )
    sun_gear = _extrude_polygon_z(oc, sun_pts, 11.0, 29.0)
    shaft_profile = [
        (5.8, 12.0),
        (10.0, 12.0),
        (10.0, SUN_FLANGE_Z0_MM),
        (SUN_FLANGE_RADIUS_MM, SUN_FLANGE_Z0_MM),
        (SUN_FLANGE_RADIUS_MM, SUN_FLANGE_Z1_MM),
        (10.0, SUN_FLANGE_Z1_MM),
        (10.0, 68.5),
        (8.5, 68.5),
        (8.5, 74.3),
        (7.8, 75.0),
        (5.8, 75.0),
    ]
    sun_shaft = _fuse(oc, sun_gear, _revolve_profile_z(oc, shaft_profile))
    sun_shaft = _cut(oc, sun_shaft, _make_cylinder(oc, (0.0, 0.0, 10.0), (0.0, 0.0, 1.0), 5.0, 66.0))
    # CNC drive flat on upper input journal (z in [69.0, 76.0], x >= 7.2)
    sun_shaft = _cut(oc, sun_shaft, _make_box(oc, (7.2, -9.5, 69.0), (10.0, 9.5, 76.0)))

    # 6. front_cover (z in [60.0, 68.0], OD=96, ID=23 bore clearing R=10 shaft, 6x M4.5 CB + face pockets)
    cover_profile = [
        (11.5, 60.0),
        (48.0, 60.0),
        (48.0, 66.8),
        (46.8, 68.0),
        (12.2, 68.0),
        (11.5, 67.3),
    ]
    front_cover = _revolve_profile_z(oc, cover_profile)
    front_cover = _cut_bolt_circle_z(
        oc, front_cover, count=6, bcd_mm=87.5, hole_dia_mm=4.5,
        z_start_mm=59.0, z_end_mm=69.0, start_angle_deg=30.0,
    )
    front_cover = _cut_bolt_circle_z(
        oc, front_cover, count=6, bcd_mm=87.5, hole_dia_mm=7.2,
        z_start_mm=64.8, z_end_mm=69.0, start_angle_deg=30.0,
    )
    front_cover = _cut_bolt_circle_z(
        oc, front_cover, count=6, bcd_mm=54.0, hole_dia_mm=13.0,
        z_start_mm=65.5, z_end_mm=69.0, start_angle_deg=0.0,
    )

    shapes_and_mats: list[tuple[str, Any, str]] = [
        ("ring_housing", housing, "anodized_slate"),
        ("brass_thrust_ring", brass_ring, "machined_brass"),
        ("planet_carrier", carrier, "anodized_titanium"),
        *[(name, shp, "hardened_steel") for name, shp in planet_shapes],
        ("sun_gear_shaft", sun_shaft, "machined_aluminum"),
        ("front_cover", front_cover, "anodized_cobalt"),
    ]

    if insert_thin_tab:
        # Outer corner radius = hypot(39.2, 2.5) = 39.28 mm < 39.50 mm bore;
        # inner tip r=15.80 mm clears R_tip_sun=14.85 by 0.95 mm and catches R_flange=17.5 by 1.70 mm.
        clip_raw = _make_box(oc, (15.8, -2.5, z_tab), (39.2, 2.5, z_tab + t_tab))
        clip = _rotate(oc, clip_raw, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), math.radians(CLIP_ANGLE_DEG))
        shapes_and_mats.append(("retaining_clip", clip, "crimson_collision"))

    parts: dict[str, dict[str, Any]] = {}
    for name, shp, mat in shapes_and_mats:
        parts[name] = _export_part_step(
            oc, shp, out_path / f"{name}.step", material=mat, part_name=name
        )

    sequence_steps = [
        {
            "parts": ("brass_thrust_ring",),
            "moving": "brass_thrust_ring",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 80.0,
            "note": "Seat slotted bronze thrust ring flush on rear housing step (z=4.0 mm)",
        },
        {
            "parts": ("planet_carrier",),
            "moving": "planet_carrier",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 85.0,
            "note": "Insert 3-lobe titanium planet carrier & hardened pins into rear bore",
        },
        {
            "parts": ("planet_gear_1", "planet_gear_2", "planet_gear_3"),
            "moving": ("planet_gear_1", "planet_gear_2", "planet_gear_3"),
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 85.0,
            "note": "Slide 3x 15-tooth hardened planet gears onto carrier pins into 48-tooth ring mesh",
        },
        {
            "parts": ("sun_gear_shaft",),
            "moving": "sun_gear_shaft",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 85.0,
            "note": "Insert 18-tooth sun gear shaft dead-center into synchronous 3-planet mesh",
        },
        {
            "parts": ("front_cover",),
            "moving": "front_cover",
            "outward": [0.0, 0.0, 1.0],
            "direction": [0.0, 0.0, -1.0],
            "travel_mm": 70.0,
            "note": "Lock CNC cobalt front bearing cover flush on housing top face (z=60.0 mm)",
        },
    ]

    expected_window = (
        [float(z_tab - SUN_FLANGE_Z1_MM), float(z_tab + t_tab - SUN_FLANGE_Z0_MM)]
        if insert_thin_tab
        else None
    )
    expected_failure_t = float(z_tab + t_tab - SUN_FLANGE_Z0_MM) if insert_thin_tab else None

    return {
        "name": "planetary_actuator",
        "out_dir": out_path,
        "parts": parts,
        "materials": {k: v["material"] for k, v in parts.items()},
        "sequence_steps": sequence_steps,
        "gear_specs": {
            "module_mm": MODULE_MM,
            "z_sun": Z_SUN,
            "z_planet": Z_PLANET,
            "z_ring": Z_RING,
            "n_planets": 3,
            "center_distance_mm": CENTER_DIST_MM,
            "gear_ratio_carrier_output": float(1.0 + Z_RING / Z_SUN),
            "radial_tip_clearance_mm": DEDENDUM_MM - ADDENDUM_MM,
        },
        "params": {
            "insert_thin_tab": bool(insert_thin_tab),
            "tab_thickness_mm": t_tab,
            "tab_z_mm": z_tab,
            "clip_angle_deg": CLIP_ANGLE_DEG,
        },
        "ground_truth": {
            "expected_static_passed": True,
            "expected_sequence_passed": not bool(insert_thin_tab),
            "expected_blocked_step_index": 4 if insert_thin_tab else None,
            "expected_blocked_step": "sun_gear_shaft" if insert_thin_tab else None,
            "thin_tab_part": "retaining_clip" if insert_thin_tab else None,
            "expected_failure_t_mm": expected_failure_t,
            "expected_collision_window_mm": expected_window,
            "sun_flange_z_mm": [SUN_FLANGE_Z0_MM, SUN_FLANGE_Z1_MM],
            "sun_flange_radius_mm": SUN_FLANGE_RADIUS_MM,
        },
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m examples.planetary_actuator_cad",
        description="Generate 8/9-part CNC robotic planetary actuator STEP assembly.",
    )
    p.add_argument("--out", type=Path, default=Path("artifacts/planetary_actuator"))
    p.add_argument("--no-clip", action="store_true", help="Omit the obstructing 0.45 mm retaining clip.")
    p.add_argument("--tab-thickness-mm", type=float, default=0.45)
    p.add_argument("--tab-z-mm", type=float, default=46.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    res = build_planetary_actuator(
        args.out,
        insert_thin_tab=not args.no_clip,
        tab_thickness_mm=args.tab_thickness_mm,
        tab_z_mm=args.tab_z_mm,
    )
    manifest_path = Path(args.out) / "manifest.json"
    manifest_path.write_text(json.dumps(res, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(f"Built {res['name']} ({len(res['parts'])} parts) -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
