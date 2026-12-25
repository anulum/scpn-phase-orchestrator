# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — An interpreter without an optional package for tests

"""Run code in an interpreter where an optional package is genuinely absent."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _site_without(root: Path, absent: frozenset[str]) -> Path:
    """Link every installed top-level entry except those of ``absent`` into ``root``."""
    root.mkdir()
    for directory in map(Path, dict.fromkeys(sys.path)):
        if directory.name not in {"site-packages", "dist-packages"}:
            continue
        for entry in directory.iterdir():
            link = root / entry.name
            package = re.split(r"[-.]", entry.name, maxsplit=1)[0]
            if package not in absent and not link.exists():
                link.symlink_to(entry)
    return root


def run_without_packages(
    folder: Path, absent: frozenset[str], body: str
) -> dict[str, object]:
    """Run ``body`` in a ``-S`` interpreter without some packages; return its JSON.

    The child's path holds the checkout's ``src`` and links to every installed
    package except those of ``absent``, so these are genuinely absent. With ``-S``
    no ``.pth`` file runs, so the child starts coverage itself when the parent
    measures child processes.

    Parameters
    ----------
    folder : Path
        Existing folder for the links, usually ``tmp_path``.
    absent : frozenset[str]
        Import names of the packages the child must not find.
    body : str
        Program text. It must print one JSON object last.

    Returns
    -------
    dict[str, object]
        The printed object.
    """
    program = (
        "import os\n"
        'measured = ("COVERAGE_PROCESS_START", "COVERAGE_PROCESS_CONFIG")\n'
        "if any(os.environ.get(name) for name in measured):\n"
        "    import coverage\n"
        "    coverage.process_startup()\n"
    ) + body
    site = _site_without(folder / "site", absent)
    source = Path(__file__).resolve().parents[1] / "src"
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(source), str(site))),
    }
    result = subprocess.run(
        [sys.executable, "-S", "-c", program],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    observed: dict[str, object] = json.loads(result.stdout.strip().splitlines()[-1])
    return observed


def run_without_rust_kernel(folder: Path, body: str) -> dict[str, object]:
    """Run ``body`` in an interpreter without ``spo_kernel``; return its JSON.

    Parameters
    ----------
    folder : Path
        Existing folder for the links, usually ``tmp_path``.
    body : str
        Program text. It must print one JSON object last.

    Returns
    -------
    dict[str, object]
        The printed object.
    """
    return run_without_packages(folder, frozenset({"spo_kernel"}), body)
