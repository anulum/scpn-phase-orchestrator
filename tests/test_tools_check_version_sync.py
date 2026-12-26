# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for check_version_sync.py

"""Run ``tools/check_version_sync.py`` on copies of the files it reads.

Each copy differs from the repository in one place, so a place that the tool
stopped reading would pass here unseen only if its row disappeared as well.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHART = "deploy/helm/Chart.yaml"
GUIDE = "docs/guide/production.md"
PACKAGE = "src/scpn_phase_orchestrator/__init__.py"
#: Label of the place, its file, and the text before and after the version.
PLACES = [
    ("pyproject.toml", "pyproject.toml", '\nversion = "', '"'),
    ("CITATION.cff", "CITATION.cff", "\nversion: ", "\n"),
    ("Cargo.toml", "spo-kernel/Cargo.toml", '\nversion = "', '"'),
    (PACKAGE, PACKAGE, '\n__version__ = "', '"'),
    ("Helm chart version", CHART, "\nversion: ", "\n"),
    ("Helm chart appVersion", CHART, '\nappVersion: "', '"'),
    (f"{GUIDE} (image)", GUIDE, "scpn-phase-orchestrator:", "\n"),
    (f"{GUIDE} (tag)", GUIDE, "git clone --branch v", " "),
]


def _version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return str(tomllib.loads(text)["project"]["version"])


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "tools/check_version_sync.py"), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Copy the files that name the version, and nothing else."""
    for name in {place[1] for place in PLACES}:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_the_repository_names_one_version() -> None:
    """Without arguments the tool reads its own checkout."""
    result = _run()
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout == f"OK: all versions = {_version()}\n"


@pytest.mark.parametrize(("label", "name", "before", "after"), PLACES)
def test_another_version_in_one_place_is_named(
    checkout: Path, label: str, name: str, before: str, after: str
) -> None:
    """The report shows every place, the odd one with its own version."""
    _replace(checkout / name, before + _version() + after, before + "0.5.0" + after)
    result = _run("--root", str(checkout))
    assert result.returncode == 1
    *places, verdict = result.stdout.splitlines()
    assert verdict == "FAIL: version mismatch"
    assert places == [
        f"  {place[0]}: {'0.5.0' if place[0] == label else _version()}"
        for place in PLACES
    ]


@pytest.mark.parametrize(("label", "name", "before", "after"), PLACES)
def test_a_place_without_a_version_is_named(
    checkout: Path, label: str, name: str, before: str, after: str
) -> None:
    """A renamed key or an unnumbered image does not count as agreement."""
    _replace(checkout / name, before + _version() + after, before + after)
    result = _run("--root", str(checkout))
    assert result.returncode == 1
    assert result.stdout == f"FAIL: could not extract version from: {label}\n"


def test_a_missing_file_is_named_and_not_a_traceback(checkout: Path) -> None:
    """Both rows of the chart are missing when the chart is."""
    (checkout / CHART).unlink()
    result = _run("--root", str(checkout))
    assert (result.returncode, result.stderr) == (1, "")
    assert re.search(r"from: Helm chart version, Helm chart appVersion$", result.stdout)
