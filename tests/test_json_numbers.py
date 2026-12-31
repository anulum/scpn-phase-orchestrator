# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — numbers that JSON does not have

"""No module writes NaN or Infinity, which are not JSON."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from scpn_phase_orchestrator.adapters.neuromorphic_ir_export import NeuromorphicIRGraph

SOURCE = Path(__file__).resolve().parents[1] / "src"


def _lenient_writers(path: Path) -> list[int]:
    """Return the lines whose ``dump`` or ``dumps`` does not refuse such a number."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"dump", "dumps"}
            and isinstance(node.func.value, ast.Name)
            and "json" in node.func.value.id
        ):
            continue
        said = [option.value for option in node.keywords if option.arg == "allow_nan"]
        if not (said and isinstance(said[0], ast.Constant) and said[0].value is False):
            lines.append(node.lineno)
    return lines


def test_every_writer_refuses_a_number_that_json_does_not_have() -> None:
    """Without the argument Python writes text that no other parser accepts."""
    found = {
        path.relative_to(SOURCE).as_posix(): lines
        for path in sorted(SOURCE.rglob("*.py"))
        if (lines := _lenient_writers(path))
    }
    assert found == {}


@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
def test_a_graph_with_such_a_number_has_no_digest(number: float) -> None:
    """Its digest was taken over text that only Python reads."""
    graph = NeuromorphicIRGraph(nodes=(), edges=(), metadata={"dt": number})
    with pytest.raises(ValueError, match="not JSON compliant"):
        graph.canonical_json()
