# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — dependency check settings

"""What the dependency check of ``src`` leaves unreported, and why.

The lint job runs ``deptry src``: an import without a declaration (DEP001) or a
declaration without an import (DEP002) fails it. The names in ``[tool.deptry]``
are the exceptions. Each one belongs to exactly one kind below, and each kind is
held to the fact that justifies it, so an entry cannot outlive its reason.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
INSTALLATION = "docs/getting-started/installation.md"

# DEP002: declared, and no import that deptry sees.
FLOORS = {
    "anyio",
    "bleach",
    "gitpython",
    "grpcio-tools",
    "jupyter-server",
    "notebook",
    "starlette",
    "tornado",
    "urllib3",
}
APPLICATIONS = {
    "jupyter": ("docs/getting-started/troubleshooting.md", "jupyter lab notebooks/"),
    "jupyterlab": ("docs/galleries/notebooks_and_demos.md", "jupyter lab notebooks/"),
    "nbconvert": (
        ".github/workflows/ci-python-quality.yml",
        "jupyter nbconvert --execute",
    ),
    "streamlit": (
        "docs/guide/interactive_tools.md",
        "streamlit run tools/spo_studio.py",
    ),
}
LANES = {
    "pyedflib": ("bench-readers", "requirements/bench-readers-lock.txt"),
    "scpn-fusion": (
        "fusion-installed-exchange",
        "requirements/fusion-exchange-lock.txt",
    ),
    "wfdb": ("bench-readers", "requirements/bench-readers-lock.txt"),
}
PROVIDERS = {
    "opentelemetry-sdk": (
        "docs/guide/production.md",
        "from opentelemetry.sdk.trace import",
    )
}
LOADED_BY_NAME = {"neurolib": "neurolib.utils.loadData"}

# DEP001: imported, and not declared.
OPERATOR_RUNTIMES = {"lava", "sc_neurocore"}

# Both lists: entries that end on their date.
UNTIL = date(2027, 1, 31)
UNDECLARED_FOR_NOW = {"brainflow", "pylsl", "redis"}
UNUSED_FOR_NOW = {"scpn-control"}

MODULES = {
    "gitpython": "git",
    "grpcio-tools": "grpc_tools",
    "jupyter-server": "jupyter_server",
    "opentelemetry-sdk": "opentelemetry.sdk",
    "scpn-control": "scpn_control",
    "scpn-fusion": "scpn_fusion",
}


class Import(NamedTuple):
    """One import: the module, and whether the code runs without it."""

    module: str
    optional: bool


def _imports(source: str) -> Iterator[Import]:
    """Yield every absolute import and every ``import_module`` of a literal name.

    An import is optional inside a function, which runs on demand, or in the body
    of a ``try`` that handles ``ImportError`` or ``ModuleNotFoundError``.
    """

    def names(node: ast.AST) -> list[str]:
        """Return the modules a node imports, relative imports left out."""
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module is None:
                return []
            return [f"{node.module}.{alias.name}" for alias in node.names]
        if isinstance(node, ast.Call) and node.args:
            called = ast.unparse(node.func).rpartition(".")[2]
            first = node.args[0]
            if called == "import_module" and isinstance(first, ast.Constant):
                return [str(first.value)]
        return []

    def handles_absence(node: ast.Try) -> bool:
        """Return whether a ``try`` handles the absence of a module."""
        caught = [ast.unparse(h.type) for h in node.handlers if h.type is not None]
        return any(re.search(r"\b(Import|ModuleNotFound)Error\b", c) for c in caught)

    def walk(node: ast.AST, optional: bool) -> Iterator[Import]:
        """Yield the imports in a node and in everything inside it."""
        for name in names(node):
            yield Import(name, optional)
        inside = optional or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        guarded = (
            node.body if isinstance(node, ast.Try) and handles_absence(node) else []
        )
        for child in ast.iter_child_nodes(node):
            yield from walk(child, inside or child in guarded)

    yield from walk(ast.parse(source), False)


@cache
def _source_imports() -> tuple[Import, ...]:
    """Return every import in ``src``, read once for all tests."""
    return tuple(
        found
        for path in sorted((ROOT / "src").rglob("*.py"))
        for found in _imports(path.read_text(encoding="utf-8"))
    )


def _imports_of(module: str) -> list[Import]:
    """Return every import of a module or of anything below it in ``src``."""
    prefix = f"{module}."
    return [
        found for found in _source_imports() if f"{found.module}.".startswith(prefix)
    ]


def _pyproject() -> dict[str, Any]:
    """Return pyproject.toml as a mapping."""
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _declaring_lines(package: str) -> list[str]:
    """Return the pyproject lines that declare a package outside the dev extra."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    before, _, rest = text.partition("\ndev = [\n")
    after = rest.partition("\n]\n")[2].partition("\n[tool.")[0]
    declares = re.compile(rf'"{re.escape(package)}[<>=\[]')
    return [line for line in (before + after).splitlines() if declares.search(line)]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import a.b, c\n", [("a.b", False), ("c", False)]),
        ("from a import b\n", [("a.b", False)]),
        ("from . import b\nfrom .a import c\n", []),
        ("def f():\n    import a\n", [("a", True)]),
        ("async def f():\n    import a\n", [("a", True)]),
        ("class A:\n    import a\n", [("a", False)]),
        (
            "try:\n    import a\nexcept ImportError:\n    import b\n",
            [("a", 1), ("b", 0)],
        ),
        (
            "try:\n    import a\nexcept (OSError, ModuleNotFoundError):\n    1\n",
            [("a", 1)],
        ),
        ("try:\n    import a\nexcept ValueError:\n    1\n", [("a", False)]),
        ("try:\n    import a\nfinally:\n    1\n", [("a", False)]),
        ("x = [import_module('a.b').C]\n", [("a.b", False)]),
        ("importlib.import_module('a')\nimport_module(name)\nf()\n", [("a", False)]),
    ],
)
def test_the_scan_finds_each_import_form(
    source: str, expected: list[tuple[str, bool]]
) -> None:
    """The scan that the tests below rest on sees nested, guarded and named imports."""
    assert list(_imports(source)) == expected


def test_the_settings_only_name_exceptions() -> None:
    """No rule is off and nothing is excluded; dev is the one development extra."""
    table = _pyproject()["tool"]["deptry"]
    assert set(table) == {"pep621_dev_dependency_groups", "per_rule_ignores"}
    assert table["pep621_dev_dependency_groups"] == ["dev"]
    assert set(table["per_rule_ignores"]) == {"DEP001", "DEP002"}
    for path in (ROOT / "src").rglob("*.py"):
        assert "deptry:" not in path.read_text(encoding="utf-8"), path


def test_every_exception_has_exactly_one_reason() -> None:
    """The two lists hold the kinds above, each name once."""
    ignored = _pyproject()["tool"]["deptry"]["per_rule_ignores"]
    unused = [FLOORS, APPLICATIONS, LANES, PROVIDERS, LOADED_BY_NAME, UNUSED_FOR_NOW]
    undeclared = [OPERATOR_RUNTIMES, UNDECLARED_FOR_NOW]
    assert sorted(ignored["DEP002"]) == sorted(name for kind in unused for name in kind)
    assert sorted(ignored["DEP001"]) == sorted(
        name for kind in undeclared for name in kind
    )


@pytest.mark.parametrize(
    "package",
    sorted(FLOORS | set(APPLICATIONS) | set(LANES) | set(PROVIDERS) | UNUSED_FOR_NOW),
)
def test_an_unused_package_is_declared_and_not_imported(package: str) -> None:
    """A package that ``src`` starts to import, or drops, leaves the list."""
    assert _declaring_lines(package)
    assert _imports_of(MODULES.get(package, package)) == []


@pytest.mark.parametrize("package", sorted(FLOORS))
def test_a_floor_says_so_where_it_is_declared(package: str) -> None:
    """Every line that declares a floor names it a floor in its comment."""
    for line in _declaring_lines(package):
        assert "floor" in line.partition("#")[2], line


@pytest.mark.parametrize("package", sorted(APPLICATIONS))
def test_an_application_is_started_by_a_documented_command(package: str) -> None:
    """The command that starts the application is in the documentation or in CI."""
    path, command = APPLICATIONS[package]
    assert command in (ROOT / path).read_text(encoding="utf-8")


@pytest.mark.parametrize("package", sorted(LANES))
def test_a_lane_package_is_installed_by_its_job(package: str) -> None:
    """The job installs the lock, and the lock holds the package."""
    job, lock = LANES[package]
    text = (WORKFLOWS / "ci-integration.yml").read_text(encoding="utf-8")
    steps = yaml.safe_load(text)["jobs"][job]["steps"]
    install = f"pip install --require-hashes --no-deps -r {lock}"
    assert any(install in step.get("run", "") for step in steps)
    assert f"\n{package}==" in (ROOT / lock).read_text(encoding="utf-8")


@pytest.mark.parametrize("package", sorted(PROVIDERS))
def test_a_provider_is_set_up_as_documented(package: str) -> None:
    """The guide shows the user the import that sets the provider up."""
    path, command = PROVIDERS[package]
    assert command in (ROOT / path).read_text(encoding="utf-8")


@pytest.mark.parametrize("package", sorted(LOADED_BY_NAME))
def test_a_package_loaded_by_name_is_loaded(package: str) -> None:
    """``src`` loads the module by its literal name, on demand."""
    assert _imports_of(package) == [Import(LOADED_BY_NAME[package], True)]
    assert _declaring_lines(package)


@pytest.mark.parametrize("module", sorted(OPERATOR_RUNTIMES | UNDECLARED_FOR_NOW))
def test_an_undeclared_import_is_optional_and_documented(module: str) -> None:
    """SPO runs without the package, and the installation page says how to add it."""
    found = _imports_of(module)
    assert found
    assert all(entry.optional for entry in found)
    page = (ROOT / INSTALLATION).read_text(encoding="utf-8")
    section = page.partition("a package that no extra installs")[2]
    assert f"\n| `{module}` | " in section.partition("\nInstall multiple extras:")[0]


def test_a_dated_exception_ends_on_its_date() -> None:
    """After the date this fails until the entry is resolved, not extended silently."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert text.count(f"# Until {UNTIL.isoformat()}: ") == 2
    assert datetime.now(UTC).date() <= UNTIL


def test_the_lint_job_runs_the_locked_tool_last() -> None:
    """The lint job ends with deptry over ``src``, from the hash-locked tool lock."""
    text = (WORKFLOWS / "ci-static-analysis.yml").read_text(encoding="utf-8")
    step = yaml.safe_load(text)["jobs"]["lint"]["steps"][-1]
    lock = "requirements/dependency-check-tools.txt"
    assert step["run"].splitlines() == [
        f"pip install --require-hashes --no-deps -r {lock}",
        "deptry src",
    ]
    assert not {"if", "continue-on-error"} & set(step)
    assert re.search(
        r"^deptry==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        (ROOT / lock).read_text(encoding="utf-8"),
        re.MULTILINE,
    )
