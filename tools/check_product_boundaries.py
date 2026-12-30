# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - Product boundary import guard

"""Validate product-boundary imports for the Python source tree.

The boundary contract is intentionally narrower than a directory move: it
classifies genuine product namespaces while preventing the Core Engine layer
from acquiring new dependencies on runtime, integration, or experimental
surfaces.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src" / "scpn_phase_orchestrator"
PACKAGE = "scpn_phase_orchestrator"

CORE_PACKAGES = frozenset(
    {
        "actuation",
        "binding",
        "coupling",
        "exceptions",
        "imprint",
        "monitor",
        "oscillators",
        "reactor_semantics",
        "ssgf",
        "supervisor",
        "upde",
        "_array_types",
        "_audit_keys",
        "_compat",
        "_deployment",
        "_http",
        "_json_input",
        "_validation",
    }
)
RUNTIME_PACKAGES = frozenset(
    {
        "api",
        "apps",
        "artifacts",
        "assurance",
        "audit",
        "evaluation",
        "grpc_gen",
        "meta",
        "plugins",
        "reporting",
        "runtime",
        "scaffold",
        "studio",
    }
)
INTEGRATION_PACKAGES = frozenset({"adapters", "drivers"})
EXPERIMENTAL_PACKAGES = frozenset(
    {
        "autotune",
        "experimental",
        "kuramoto_layer",
        "nn",
        "simplicial_layer",
        "stuart_landau_layer",
        "ude",
        "visualization",
    }
)
EXPERIMENTAL_SUFFIXES = ("_go", "_julia", "_mojo", "_webgpu")
FORBIDDEN_CORE_TARGETS = frozenset({"runtime", "integrations", "experimental"})
FORBIDDEN_INTEGRATION_TARGETS = frozenset({"runtime", "experimental"})
CORE_ACCELERATOR_PORT_IMPORTS = frozenset(
    {
        "scpn_phase_orchestrator.experimental.accelerators.coupling._attnres_go",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._attnres_julia",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._attnres_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._hodge_go",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._hodge_julia",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._hodge_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._spectral_go",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._spectral_julia",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._spectral_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._spatial_modulator_go",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._spatial_modulator_julia",
        "scpn_phase_orchestrator.experimental.accelerators.coupling._spatial_modulator_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._chimera_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._chimera_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._chimera_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._embedding_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._embedding_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._embedding_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._entropy_prod_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._entropy_prod_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._entropy_prod_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._itpc_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._itpc_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._itpc_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._koopman_edmd_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._koopman_edmd_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._koopman_edmd_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._lyapunov_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._lyapunov_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._lyapunov_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._twin_confidence_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._twin_confidence_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._twin_confidence_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._npe_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._npe_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._npe_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._opt_entropy_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._opt_entropy_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._opt_entropy_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._pid_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._pid_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._pid_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._poincare_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._poincare_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._poincare_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._psychedelic_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._psychedelic_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._psychedelic_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._recurrence_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._recurrence_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._recurrence_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._merge_window_rust",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._te_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._te_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._te_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._winding_go",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._winding_julia",
        "scpn_phase_orchestrator.experimental.accelerators.monitor._winding_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._basin_stability_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._basin_stability_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._basin_stability_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._delay_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._delay_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._delay_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._engine_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._engine_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._engine_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._engine_webgpu",
        "scpn_phase_orchestrator.experimental.accelerators.upde._envelope_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._envelope_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._envelope_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._geometric_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._geometric_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._geometric_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._hypergraph_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._hypergraph_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._hypergraph_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._inertial_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._inertial_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._inertial_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._market_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._market_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._market_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._order_params_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._order_params_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._order_params_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._pac_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._pac_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._pac_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._reduction_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._reduction_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._reduction_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._simplicial_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._simplicial_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._simplicial_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._splitting_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._splitting_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._splitting_mojo",
        "scpn_phase_orchestrator.experimental.accelerators.upde._swarmalator_go",
        "scpn_phase_orchestrator.experimental.accelerators.upde._swarmalator_julia",
        "scpn_phase_orchestrator.experimental.accelerators.upde._swarmalator_mojo",
    }
)


@dataclass(frozen=True)
class ImportViolation:
    """A single forbidden product-boundary dependency."""

    path: Path
    line: int
    source_boundary: str
    target_boundary: str
    imported_module: str


def iter_python_files(root: Path = SRC_ROOT) -> list[Path]:
    """Return tracked source-like Python files below ``root`` in stable order."""
    return sorted(
        path
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts and path.is_file()
    )


def module_name(path: Path) -> str:
    """Convert a source file path into its importable module name."""
    rel = path.relative_to(SRC_ROOT).with_suffix("")
    parts = rel.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join((PACKAGE, *parts)) if parts else PACKAGE


def _top_level(module: str) -> str | None:
    if module == PACKAGE:
        return None
    prefix = f"{PACKAGE}."
    if not module.startswith(prefix):
        return None
    rest = module[len(prefix) :]
    return rest.split(".", 1)[0]


def classify_module(module: str) -> str | None:
    """Classify ``module`` into one of the product boundaries.

    Returns ``None`` for external imports and the package root. Language shim
    modules keep their experimental classification even when physically stored
    under a core package during the migration window.
    """
    if not module.startswith(PACKAGE):
        return None
    leaf = module.rsplit(".", 1)[-1]
    if leaf.endswith(EXPERIMENTAL_SUFFIXES):
        return "experimental"

    top = _top_level(module)
    if top is None:
        return "shared"
    if top in CORE_PACKAGES:
        return "core"
    if top in RUNTIME_PACKAGES:
        return "runtime"
    if top in INTEGRATION_PACKAGES:
        return "integrations"
    if top in EXPERIMENTAL_PACKAGES:
        return "experimental"
    return "unclassified"


def imported_modules(path: Path) -> list[tuple[int, str]]:
    """Extract absolute import module names from ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[tuple[int, str]] = []
    current_module = module_name(path)
    current_package = (
        current_module
        if path.name == "__init__.py"
        else current_module.rsplit(".", 1)[0]
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module is None and node.level == 0:
                continue
            if node.level:
                base_parts = current_package.split(".")
                trim = node.level - 1
                if trim >= len(base_parts):
                    continue
                prefix = ".".join(base_parts[: len(base_parts) - trim])
                module = f"{prefix}.{node.module}" if node.module else prefix
            else:
                module = node.module or ""
            imports.append((node.lineno, module))
    return imports


def find_violations(paths: Iterable[Path]) -> list[ImportViolation]:
    """Find forbidden imports according to the product-boundary contract."""
    violations: list[ImportViolation] = []
    for path in paths:
        source_module = module_name(path)
        source_boundary = classify_module(source_module)
        if source_boundary not in {"core", "integrations"}:
            continue
        for line, imported_module in imported_modules(path):
            target_boundary = classify_module(imported_module)
            forbidden_targets = (
                FORBIDDEN_CORE_TARGETS
                if source_boundary == "core"
                else FORBIDDEN_INTEGRATION_TARGETS
            )
            if target_boundary not in forbidden_targets:
                continue
            if imported_module in CORE_ACCELERATOR_PORT_IMPORTS:
                continue
            violations.append(
                ImportViolation(
                    path=path,
                    line=line,
                    source_boundary=source_boundary,
                    target_boundary=target_boundary,
                    imported_module=imported_module,
                )
            )
    return violations


def find_core_accelerator_port_imports(paths: Iterable[Path]) -> set[str]:
    """Return core accelerator port imports still used by Core Engine modules."""
    used: set[str] = set()
    for path in paths:
        source_module = module_name(path)
        source_boundary = classify_module(source_module)
        if source_boundary != "core":
            continue
        for _, imported_module in imported_modules(path):
            if imported_module in CORE_ACCELERATOR_PORT_IMPORTS:
                used.add(imported_module)
    return used


def find_unclassified_modules(paths: Iterable[Path]) -> set[str]:
    """Return first-party modules that are not assigned to a product boundary."""
    unclassified: set[str] = set()
    for path in paths:
        source_module = module_name(path)
        if classify_module(source_module) == "unclassified":
            unclassified.add(source_module)
        for _, imported_module in imported_modules(path):
            if classify_module(imported_module) == "unclassified":
                unclassified.add(imported_module)
    return unclassified


def _format_path(path: Path) -> str:
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(arg) for arg in args] if args else iter_python_files()
    violations = find_violations(paths)
    stale_accelerator_port_imports = (
        CORE_ACCELERATOR_PORT_IMPORTS - find_core_accelerator_port_imports(paths)
        if not args
        else frozenset()
    )
    unclassified_modules = find_unclassified_modules(paths)
    if violations:
        print("ERROR: product-boundary import violations detected")
        for violation in violations:
            print(
                f"  {_format_path(violation.path)}:{violation.line}: "
                f"{violation.source_boundary} must not import "
                f"{violation.target_boundary}: {violation.imported_module}"
            )
        return 1

    if unclassified_modules:
        print("ERROR: unclassified first-party modules detected")
        for module in sorted(unclassified_modules):
            print(f"  {module}")
        return 1

    if stale_accelerator_port_imports:
        print("ERROR: stale core accelerator port allowlist entries detected")
        for imported_module in sorted(stale_accelerator_port_imports):
            print(f"  {imported_module}")
        return 1

    print(f"OK: product boundaries hold for {len(paths)} Python files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
