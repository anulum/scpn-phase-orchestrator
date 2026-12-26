#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Version sync guard

"""Require one release version in every file that names it.

The Helm chart and the production guide belong to the set because they name the
container image of the release; an old number there names an image that the
registry may not hold.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Label, file and the pattern whose group is the version.
PLACES = (
    ("pyproject.toml", "pyproject.toml", r'^version *= *"([^"]+)"'),
    ("CITATION.cff", "CITATION.cff", r"^version: *(\S+)"),
    ("Cargo.toml", "spo-kernel/Cargo.toml", r'^version *= *"([^"]+)"'),
    (
        "src/scpn_phase_orchestrator/__init__.py",
        "src/scpn_phase_orchestrator/__init__.py",
        r'^__version__ *= *"([^"]+)"',
    ),
    ("Helm chart version", "deploy/helm/Chart.yaml", r"^version: *(\S+)"),
    ("Helm chart appVersion", "deploy/helm/Chart.yaml", r'^appVersion: *"([^"]+)"'),
    (
        "docs/guide/production.md (image)",
        "docs/guide/production.md",
        r"^docker pull ghcr\.io/anulum/scpn-phase-orchestrator:(\d\S*)$",
    ),
    (
        "docs/guide/production.md (tag)",
        "docs/guide/production.md",
        r"^git clone --branch v(\d\S*) ",
    ),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the versions and return the exit code.

    Parameters
    ----------
    argv : Sequence[str] or None
        Command-line arguments; ``None`` reads them from ``sys.argv``.

    Returns
    -------
    int
        0 when every place names the same version, otherwise 1.
    """
    parser = argparse.ArgumentParser(
        description="Require one release version in every file that names it."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout to read")
    root = parser.parse_args(argv).root

    versions: dict[str, str] = {}
    missing = []
    for label, name, pattern in PLACES:
        path = root / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        found = re.search(pattern, text, re.MULTILINE)
        if found is None:
            missing.append(label)
        else:
            versions[label] = found.group(1)
    if missing:
        print(f"FAIL: could not extract version from: {', '.join(missing)}")
        return 1

    if len(set(versions.values())) != 1:
        for label, version in versions.items():
            print(f"  {label}: {version}")
        print("FAIL: version mismatch")
        return 1

    print(f"OK: all versions = {versions['pyproject.toml']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
