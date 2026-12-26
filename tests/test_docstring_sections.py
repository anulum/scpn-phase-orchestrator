# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Docstring sections of the API pages

"""The site must read the docstrings in the style in which they are written.

With another style the pages show the sections as plain text: no table of
parameters, no return types, no exceptions.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path

import griffe
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "scpn_phase_orchestrator"
SECTIONS = {
    "Parameters": griffe.DocstringSectionKind.parameters,
    "Returns": griffe.DocstringSectionKind.returns,
    "Raises": griffe.DocstringSectionKind.raises,
}


def _site_style() -> str:
    """Return the style that ``mkdocs.yml`` names; no page may name another."""
    pages = sorted((ROOT / "docs").rglob("*.md"))
    named = {
        path.name: re.findall(r"^\s+docstring_style: (\w+)$", text, re.MULTILINE)
        for path in [ROOT / "mkdocs.yml", *pages]
        if "docstring_style:" in (text := path.read_text(encoding="utf-8"))
    }
    assert list(named) == ["mkdocs.yml"], named
    (style,) = named["mkdocs.yml"]
    return str(style)


def _documented(scope: griffe.Object) -> Iterator[griffe.Object]:
    if scope.docstring is not None:
        yield scope
    for member in scope.members.values():
        if isinstance(member, griffe.Object):
            yield from _documented(member)


def test_the_site_reads_every_section_that_the_source_writes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each underlined heading becomes its section, for parameters that exist."""
    style = griffe.Parser(_site_style())
    package = griffe.load(PACKAGE, search_paths=[ROOT / "src"], resolve_aliases=False)
    assert isinstance(package, griffe.Module)
    written = dict.fromkeys(SECTIONS, 0)
    unread = []
    with caplog.at_level(logging.DEBUG, logger="griffe"):
        caplog.clear()
        for item in _documented(package):
            assert item.docstring is not None
            kinds = {section.kind for section in item.docstring.parse(style)}
            for heading, kind in SECTIONS.items():
                if re.search(rf"^{heading}\n-+$", item.docstring.value, re.MULTILINE):
                    written[heading] += 1
                    if kind not in kinds:
                        unread.append(f"{item.path}: {heading}")
    assert min(written.values()) > 0, written
    assert unread == []
    unknown = "does not appear in the function signature"
    assert [m for m in caplog.messages if unknown in m] == []
