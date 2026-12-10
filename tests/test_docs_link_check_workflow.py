# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — documentation link check policy tests

"""Every local link and fragment of the built documentation must resolve.

The docs workflow builds the site, installs the lychee release binary only
after its SHA-256 matches the published digest, and checks the built site
offline, fragments included, from a root that holds it at the published path.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _validate_steps() -> list[dict[str, Any]]:
    """Return the steps of the docs build-and-check job."""
    path = ROOT / ".github/workflows/docs.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["validate"]["steps"]
    assert isinstance(steps, list)
    return steps


def _named(name: str) -> dict[str, Any]:
    """Return the single step with the given name."""
    (step,) = [step for step in _validate_steps() if step.get("name") == name]
    return step


def test_lychee_binary_is_checked_against_the_published_digest() -> None:
    """The release archive is used only after a strict SHA-256 check."""
    install = _named("Install the verified lychee release")
    assert install["env"] == {
        "LYCHEE_VERSION": "0.24.2",
        "LYCHEE_SHA256": (
            "1f4e0ef7f6554a6ed33dd7ac144fb2e1bbed98598e7af973042fc5cd43951c9a"
        ),
    }
    assert "sha256sum --check --strict" in install["run"]
    assert "--proto '=https'" in install["run"]


def test_built_site_is_checked_offline_with_fragments_after_the_build() -> None:
    """The check follows the strict build, offline, with fragments, at the site path."""
    steps = _validate_steps()
    runs = [step.get("run", "") for step in steps]
    build = runs.index("mkdocs build --strict")
    check = _named("Check every local link and fragment of the built site")
    assert steps.index(check) > build
    command = check["run"]
    for flag in ("--offline", "--include-fragments", "--no-progress", "--root-dir"):
        assert flag in command
    assert "--index-files index.html" in command
    assert '"$RUNNER_TEMP/published/scpn-phase-orchestrator"' in command
    mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    site_url = re.search(r"^site_url:\s*(\S+)\s*$", mkdocs, re.MULTILINE)
    assert site_url is not None
    assert site_url.group(1).rstrip("/").endswith("/scpn-phase-orchestrator")
