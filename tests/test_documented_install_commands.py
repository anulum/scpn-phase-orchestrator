# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Documented install command tests

"""Every ``pip install`` that a reader can copy must install what it says.

A name that nobody holds on the package index can be registered by a stranger,
whose code would then run on the reader's machine. A test cannot ask the index,
so a new name fails here until it is looked up and recorded.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Distributions that the commands name. Each was looked up on 2026-12-26
#: (``https://pypi.org/pypi/<name>/json`` answered 200).
ON_THE_INDEX = frozenset(
    {
        "andes",
        "equinox",
        "fastapi",
        "grpcio",
        "grpcio-tools",
        "jax",
        "jaxlib",
        "maturin",
        "mutmut",
        "neurolib",
        "opentelemetry-exporter-otlp-proto-grpc",
        "pip",
        "pymodbus",
        "rtamt",
        "sc-neurocore",
        "scpn-phase-orchestrator",
        "spo-kernel",
        "streamlit",
        "uvicorn",
        "websockets",
    }
)

# A word may stand in quotation marks. The command ends where the text goes on:
# at a closing mark or bracket, a comment, or the next command of the shell.
_WORD = r"""(?:"[^"\n]+"|'[^'\n]+'|[\w./-][^\s"'`#&|;()]*)"""
_COMMAND = re.compile(rf"pip install((?:[ ]+{_WORD})+)")
_REQUIREMENT = re.compile(
    r"(?P<name>[A-Za-z0-9][\w.-]*|\.)(?:\[(?P<extras>[\w,-]+)\])?(?:[<>=!~]=?[\w.*]+)?"
)


def _public_files() -> list[Path]:
    git = shutil.which("git")
    assert git is not None
    listing = subprocess.run(
        [git, "-C", str(ROOT), "ls-files", "-z", "*.md", "*.py"],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout.decode("utf-8")
    skipped = ("CHANGELOG.md", "tests/")
    return [ROOT / n for n in listing.split("\0") if n and not n.startswith(skipped)]


def _requirements() -> dict[str, list[str]]:
    """Return the places of each requirement, quotation marks included."""
    found: dict[str, list[str]] = {}
    for path in _public_files():
        for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            for command in _COMMAND.findall(line):
                words = iter(re.findall(_WORD, command))
                for word in words:
                    if word in {"-r", "-c"}:
                        next(words, None)
                    elif not word.startswith("-"):
                        place = f"{path.relative_to(ROOT)}:{number}"
                        found.setdefault(word, []).append(place)
    return found


def test_each_command_names_a_recorded_distribution_and_an_extra_that_exists() -> None:
    """The record holds every name and no name that has gone."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    named = set()
    for word, places in _requirements().items():
        requirement = _REQUIREMENT.fullmatch(word.strip("\"'"))
        assert requirement, (word, places)
        name = requirement["name"]
        if name != ".":
            named.add(name)
        if name in {".", project["name"]} and requirement["extras"]:
            extras = set(requirement["extras"].split(","))
            assert extras <= set(project["optional-dependencies"]), (word, places)
    assert named == ON_THE_INDEX


def test_a_version_bound_stands_in_quotation_marks() -> None:
    """Without them the shell takes ``>`` for a file and drops the bound."""
    assert {
        word: places
        for word, places in _requirements().items()
        if word[0] not in "\"'" and set(word) & set("<>")
    } == {}
