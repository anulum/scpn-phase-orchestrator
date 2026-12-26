# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests named by workflows, tools and pages

"""A test that a hosted job, a tool or a page names is in the repository.

A job that names a removed file fails only on the hosted runner, and a deselected name
that is gone selects nothing without a word.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAMED = re.compile(r"(?<![\w/.-])((?:native-)?tests/[\w/.-]+\.py)((?:::\w+)*)")
SOURCES = [
    *(ROOT / ".github" / "workflows").glob("*.yml"),
    *(ROOT / "tools").glob("*.py"),
    *ROOT.glob("*.md"),
    *(ROOT / "docs").rglob("*.md"),
]
HISTORY = {"CHANGELOG.md", "changelog.md"}  # these name files of earlier releases


def _named_tests() -> Iterator[tuple[str, str, str]]:
    """Yield each source with the file and the ``::`` names that it gives."""
    for source in SOURCES:
        place = source.relative_to(ROOT)
        if source.name in HISTORY or place.parts[:2] == ("docs", "internal"):
            continue
        for file, names in NAMED.findall(source.read_text(encoding="utf-8")):
            yield str(place), file, names


def _defines(file: Path, names: list[str]) -> bool:
    """Tell whether ``file`` defines the class and function with these names."""
    body: list[ast.stmt] = ast.parse(file.read_text(encoding="utf-8")).body
    for name in names:
        found = [
            node
            for node in body
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name == name
        ]
        if not found:
            return False
        body = found[0].body
    return True


@pytest.mark.parametrize("kind", [".yml", ".py", ".md"])
def test_every_named_test_is_in_the_repository(kind: str) -> None:
    """The workflows, the tools and the pages are read separately."""
    named = {found for found in _named_tests() if found[0].endswith(kind)}

    assert named
    assert [
        f"{source}: {file}{names}"
        for source, file, names in sorted(named)
        if not (ROOT / file).is_file()
        or not _defines(ROOT / file, names.split("::")[1:])
    ] == []
