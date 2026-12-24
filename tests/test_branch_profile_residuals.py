# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — pins of the reviewed coverage residuals
"""The reviewed residuals must name the present thresholds and guard lines.

``tools/branch_coverage_profiles.py`` refuses every profile when a pin is stale,
but it runs in the last job of the hosted workflow only. The reviewed sources are
listed here by name, so that a search for the users of a changed file finds this
module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESIDUALS = json.loads(
    (ROOT / "tools/branch_profile_residuals.json").read_text(encoding="utf-8")
)
REVIEWED = (
    "src/scpn_phase_orchestrator/coupling/ei_balance.py",
    "src/scpn_phase_orchestrator/upde/delay.py",
    "src/scpn_phase_orchestrator/upde/sheaf_engine.py",
    "src/scpn_phase_orchestrator/upde/sparse_engine.py",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_the_thresholds_are_the_reviewed_ones() -> None:
    thresholds = ROOT / "tools/coverage_guard_branch_thresholds.json"
    assert _sha256(thresholds.read_bytes()) == RESIDUALS["thresholds_sha256"]


def test_the_list_of_reviewed_sources_is_complete() -> None:
    assert sorted(RESIDUALS["files"]) == sorted(REVIEWED)


@pytest.mark.parametrize("name", REVIEWED)
def test_every_reviewed_guard_stands_at_its_line(name: str) -> None:
    entry = RESIDUALS["files"][name]
    source = (ROOT / name).read_bytes()
    lines = source.splitlines(keepends=True)

    present = {
        number: _sha256(lines[int(number) - 1]) for number in entry["line_hashes"]
    }
    assert present == entry["line_hashes"]
    assert _sha256(source) == entry["source_sha256"]
