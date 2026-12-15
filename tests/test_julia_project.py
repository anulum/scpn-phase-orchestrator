# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia environment declaration
"""Hold julia/Project.toml to the Julia sources and to juliacall's bound.

The Julia backends are loaded by juliacall, which resolves the bound in
``juliapkg.json``. ``julia/Project.toml`` declares the same floor and the
packages the sources import, so a new ``using`` or a raised floor that is not
declared fails here.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JULIA = ROOT / "julia"
USING = re.compile(
    r"^\s*(?:using|import)\s+([A-Z][A-Za-z0-9_]*(?:\s*,\s*[A-Z][A-Za-z0-9_]*)*)\s*(?::.*)?$"
)
STANDARD_LIBRARIES = {
    "InteractiveUtils": "b77e0a4c-d291-57a0-90e8-8db25a27a240",
    "LinearAlgebra": "37e2e46d-f89d-539d-b4ee-838fcccc9c8e",
    "Test": "8dfed614-e22c-5e08-85e1-65c5234f0b40",
}


def imported_packages(source: str) -> set[str]:
    """Return the packages a Julia source loads with ``using`` or ``import``.

    Local modules (``using .Name``) and prose lines are not packages.
    """
    names: set[str] = set()
    for line in source.splitlines():
        match = USING.match(line)
        if match:
            names.update(name.strip() for name in match.group(1).split(","))
    return names


def _project() -> dict[str, dict[str, object]]:
    return tomllib.loads((JULIA / "Project.toml").read_text(encoding="utf-8"))


def _imports(tests: bool) -> set[str]:
    names: set[str] = set()
    for path in sorted(JULIA.glob("*.jl")):
        if path.name.startswith("test_") is tests:
            names |= imported_packages(path.read_text(encoding="utf-8"))
    return names


def test_import_scanner_reads_package_lines_only() -> None:
    """Package imports count; local modules and prose do not."""
    source = (
        "using LinearAlgebra\n"
        "  import Test, InteractiveUtils\n"
        "using .Local\n"
        "  using the sincos form\n"
        "using Base: sum\n"
    )
    assert imported_packages(source) == {
        "LinearAlgebra",
        "Test",
        "InteractiveUtils",
        "Base",
    }


def test_runtime_dependencies_are_exactly_the_source_imports() -> None:
    """Every package a backend source loads is declared, and nothing else."""
    deps = _project()["deps"]
    assert set(deps) == _imports(tests=False)
    for name, uuid in deps.items():
        assert STANDARD_LIBRARIES[name] == uuid


def test_test_only_packages_are_extras_of_the_test_target() -> None:
    """Packages only the Julia test files load are test extras."""
    project = _project()
    extras = project["extras"]
    assert set(extras) == _imports(tests=True) - set(project["deps"])
    for name, uuid in extras.items():
        assert STANDARD_LIBRARIES[name] == uuid
    assert project["targets"] == {"test": sorted(extras)}


def test_julia_floor_matches_juliacall_bound() -> None:
    """The declared floor is the bound juliacall resolves at run time."""
    bound = json.loads(
        (ROOT / "src/scpn_phase_orchestrator/juliapkg.json").read_text(encoding="utf-8")
    )["julia"]
    assert bound.startswith("^")
    compat = _project()["compat"]
    assert compat["julia"] == bound.removeprefix("^")
    assert set(compat) == set(_project()["deps"]) | {"julia"}


@pytest.mark.parametrize(
    "line",
    ["using LinearAlgebra, Statistics", "import Random: seed!"],
)
def test_an_undeclared_import_is_detected(line: str) -> None:
    """A new import would change the source set and fail the equality above."""
    assert imported_packages(line) - set(_project()["deps"])
