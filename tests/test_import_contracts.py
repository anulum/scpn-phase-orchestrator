# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Import contract lane tests

"""Hold the import contracts to the product boundaries and to their CI step.

``lint-imports`` follows imports through other modules; the boundary tool reads
direct ones. Both must name the same packages, or a package that one of them
does not know could join the wrong side unseen.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

from tools import check_product_boundaries as boundaries

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "scpn_phase_orchestrator"


def _in_source(group: frozenset[str]) -> set[str]:
    """Return the names of ``group`` that exist as a package or module."""
    root = ROOT / "src" / PACKAGE
    return {
        f"{PACKAGE}.{name}"
        for name in group
        if (root / name / "__init__.py").is_file() or (root / f"{name}.py").is_file()
    }


CORE = _in_source(boundaries.CORE_PACKAGES)
RUNTIME = _in_source(boundaries.RUNTIME_PACKAGES)
PORTS = _in_source(boundaries.INTEGRATION_PACKAGES)
RESEARCH = _in_source(boundaries.EXPERIMENTAL_PACKAGES)


def test_the_contracts_name_the_packages_of_the_boundary_map() -> None:
    """Three contracts, no exception, and exactly the packages of the map."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    settings = tomllib.loads(text)["tool"]["importlinter"]
    contracts = settings.pop("contracts")
    assert settings == {"root_package": PACKAGE}
    options = {"name", "type", "source_modules", "forbidden_modules"}
    assert all(set(contract) == options for contract in contracts)
    assert {contract["type"] for contract in contracts} == {"forbidden"}
    pairs = [(set(c["source_modules"]), set(c["forbidden_modules"])) for c in contracts]
    assert pairs == [
        (CORE, RUNTIME | PORTS),
        (PORTS, RUNTIME),
        (CORE | PORTS, RESEARCH - {f"{PACKAGE}.experimental"}),
    ]


def test_only_the_accelerators_live_beside_the_named_experimental_packages() -> None:
    """The third contract leaves ``experimental`` out; nothing else may hide there."""
    folder = ROOT / "src" / PACKAGE / "experimental"
    modules = {path.stem for path in folder.glob("*.py")}
    packages = {path.parent.name for path in folder.glob("*/__init__.py")}
    assert modules == {"__init__"}
    assert packages == {"accelerators"}


def test_the_linkage_job_runs_the_locked_tool_last() -> None:
    """The job ends with ``lint-imports`` from the hash-locked tool lock."""
    text = (ROOT / ".github/workflows/ci-static-analysis.yml").read_text(
        encoding="utf-8"
    )
    step = yaml.safe_load(text)["jobs"]["module-linkage"]["steps"][-1]
    lock = "requirements/import-contract-tools.txt"
    assert step["run"].splitlines() == [
        f"pip install --require-hashes --no-deps -r {lock}",
        "lint-imports --no-cache",
    ]
    assert not {"if", "continue-on-error"} & set(step)
    assert re.search(
        r"^import-linter==\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        (ROOT / lock).read_text(encoding="utf-8"),
        re.MULTILINE,
    )
