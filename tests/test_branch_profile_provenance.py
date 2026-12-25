# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Ownership text of the branch profile artifacts

"""The artifacts of the branch profiles carry the year in which they were made."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from tools.branch_profile_provenance import (
    artifact_license,
    dump_json,
    license_artifact,
)


@pytest.mark.parametrize(
    ("made", "year"), [(date(2026, 12, 31), 2026), (date(2027, 1, 1), 2027)]
)
def test_the_end_year_is_the_year_of_the_artifact(made: date, year: int) -> None:
    """The turn of the year changes all four lines and nothing else."""
    lines = artifact_license(made).splitlines()

    assert lines[2:4] == [
        f"# © Concepts 1996–{year} Miroslav Šotek. All rights reserved.",
        f"# © Code 2020–{year} Miroslav Šotek. All rights reserved.",
    ]
    assert lines[7:] == [
        f"# SPDX-FileCopyrightText: Concepts 1996–{year} Miroslav Šotek",
        f"# SPDX-FileCopyrightText: Code 2020–{year} Miroslav Šotek",
    ]


def test_an_artifact_gets_its_ownership_text_once(tmp_path: Path) -> None:
    """The file keeps its bytes, and an existing text is not written again."""
    receipt = tmp_path / "receipt.json"
    before = datetime.now(UTC).date()
    dump_json(receipt, {"b": 1, "a": 2})
    after = datetime.now(UTC).date()
    sidecar = tmp_path / "receipt.json.license"

    assert json.loads(receipt.read_text(encoding="utf-8")) == {"a": 2, "b": 1}
    written = sidecar.read_text(encoding="utf-8")
    assert written in {artifact_license(before), artifact_license(after)}

    sidecar.write_text("kept\n", encoding="utf-8")
    license_artifact(receipt)
    assert sidecar.read_text(encoding="utf-8") == "kept\n"
