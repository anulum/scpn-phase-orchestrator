# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — CodeMeta record agreement
"""Hold codemeta.json to the citation and archive metadata it restates.

A release bump that changes CITATION.cff but forgets codemeta.json fails here,
so software harvesters never read a stale record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _records() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return the CodeMeta, citation and Zenodo records as parsed mappings."""
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert isinstance(codemeta, dict)
    assert isinstance(citation, dict)
    assert isinstance(zenodo, dict)
    return codemeta, citation, zenodo


def test_codemeta_restates_the_release_metadata() -> None:
    """Name, version, date, DOI, licence and repository agree with CITATION.cff."""
    codemeta, citation, _ = _records()
    assert codemeta["@context"] == "https://w3id.org/codemeta/3.0"
    assert codemeta["type"] == "SoftwareSourceCode"
    assert codemeta["name"] == citation["title"]
    assert codemeta["version"] == str(citation["version"])
    assert codemeta["datePublished"] == citation["date-released"]
    assert codemeta["identifier"] == "https://doi.org/" + citation["doi"]
    assert codemeta["license"] == "https://spdx.org/licenses/" + citation["license"]
    assert codemeta["codeRepository"] == citation["repository-code"]
    assert codemeta["issueTracker"] == citation["repository-code"] + "/issues"


def test_codemeta_version_is_the_package_version() -> None:
    """The record names the version pyproject.toml declares."""
    codemeta, _, _ = _records()
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'\nversion = "{codemeta["version"]}"\n' in pyproject


def test_codemeta_restates_the_archive_description_and_keywords() -> None:
    """Description and keywords are the archive record's, word for word."""
    codemeta, _, zenodo = _records()
    assert codemeta["description"] == zenodo["description"]
    assert codemeta["keywords"] == zenodo["keywords"]


def test_codemeta_authors_are_the_citation_authors() -> None:
    """Each CodeMeta author is the citation author at the same position."""
    codemeta, citation, _ = _records()
    authors = codemeta["author"]
    assert len(authors) == len(citation["authors"])
    for author, cited in zip(authors, citation["authors"], strict=True):
        assert author["type"] == "Person"
        assert author["id"] == cited["orcid"]
        assert author["givenName"] == cited["given-names"]
        assert author["familyName"] == cited["family-names"]


def test_codemeta_languages_are_maintained_in_the_tree() -> None:
    """Every declared language has tracked sources in the repository."""
    codemeta, _, _ = _records()
    carriers = {
        "Python": ROOT / "src" / "scpn_phase_orchestrator",
        "Rust": ROOT / "spo-kernel" / "Cargo.toml",
        "TypeScript": ROOT / "studio-web" / "tsconfig.json",
        "Go": ROOT / "go" / "go.mod",
        "Julia": ROOT / "julia" / "basin_stability.jl",
        "Mojo": ROOT / "mojo" / "basin_stability.mojo",
        "Lean": ROOT / "formal" / "lean" / "lakefile.lean",
    }
    assert set(codemeta["programmingLanguage"]) == set(carriers)
    for language, carrier in carriers.items():
        assert carrier.exists(), language
