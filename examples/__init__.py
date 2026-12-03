"""Parametric showcase CAD fixtures and benchmark assemblies for ``runout``."""

from __future__ import annotations

from .fixtures_cad import (
    build_all_fixtures,
    build_compound_gearbox,
    build_qdd_actuator,
    build_ribbed_dfm_housing,
    build_tight_slide_fixture,
)

__all__ = [
    "build_qdd_actuator",
    "build_compound_gearbox",
    "build_tight_slide_fixture",
    "build_ribbed_dfm_housing",
    "build_all_fixtures",
]
