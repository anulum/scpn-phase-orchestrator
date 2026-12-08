# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — accelerator boundary re-export tests

"""Each public accelerator boundary module re-exports exactly its target.

The boundary modules under the public packages forward an experimental
accelerator module by explicit import and ``__all__``. These tests find every
such module, import it with its target and require the same ``__all__`` and
the identical objects, so a name added to a target cannot go missing from its
boundary module unnoticed.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src"
PACKAGE = SOURCE / "scpn_phase_orchestrator"
DOCSTRING = "Production accelerator boundary forwarding module."


def _boundary_modules() -> list[tuple[str, str]]:
    """Return (boundary module, target module) for every boundary module."""
    pairs: list[tuple[str, str]] = []
    for path in sorted(PACKAGE.rglob("_*.py")):
        if "experimental" in path.relative_to(PACKAGE).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if ast.get_docstring(tree) != DOCSTRING:
            continue
        sources = [
            node
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.level == 2
        ]
        assert len(sources) == 1, path
        parts = path.relative_to(SOURCE).with_suffix("").parts
        pairs.append((".".join(parts), f"{parts[0]}.{sources[0].module}"))
    return pairs


BOUNDARY_MODULES = _boundary_modules()


def test_every_boundary_module_is_found() -> None:
    """The scan finds all 95 boundary modules, each with one source import."""
    assert len(BOUNDARY_MODULES) == 95


@pytest.mark.parametrize(
    ("module_name", "target_name"),
    BOUNDARY_MODULES,
    ids=[module.split(".", 1)[1] for module, _ in BOUNDARY_MODULES],
)
def test_boundary_module_reexports_its_target(
    module_name: str, target_name: str
) -> None:
    """The boundary module exports its target's names as the same objects."""
    module = importlib.import_module(module_name)
    target = importlib.import_module(target_name)
    assert module.__all__ == target.__all__
    for name in module.__all__:
        assert getattr(module, name) is getattr(target, name), name
