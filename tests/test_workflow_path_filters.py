# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Path filters of the hosted workflows

"""A path filter that matches nothing silently stops its workflow."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.yml"))


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.stem)
def test_every_path_filter_matches_something(workflow: Path) -> None:
    """A module that became a package keeps its workflow."""
    document = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    events = document[True]  # YAML 1.1 reads the key ``on`` as a boolean
    filters = {
        item.removeprefix("!")
        for event in (events.values() if isinstance(events, dict) else ())
        if isinstance(event, dict)
        for key in ("paths", "paths-ignore")
        for item in event.get(key, ())
    }
    assert [item for item in sorted(filters) if not any(ROOT.glob(item))] == []
