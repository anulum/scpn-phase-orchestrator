#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Public interface guard

"""Fail when the public interface broke since the last release without a record.

For Python, griffe reads the sources of the last release tag and those of the checkout,
without importing them, and names every public object that was removed or that callers
can no longer use in the same way. Public is what the ``__all__`` of a module lists;
in a module without one, every name without an underscore. For Rust, ``--rust`` reads
what ``cargo semver-checks`` printed about the crates of the kernel.

``tools/api_breaks.json`` holds the intended breaks since each release: the line that
this tool prints, and the reason with what a caller does instead. A break without a
record fails, and so does a record of a break that is not there. After a release its
tag begins an empty list, and the older lists stay as the history of what an upgrade
changes.

Both programs compare names and parameters. A function that returns another type or
behaves differently passes. Such a break is written under ``unchecked``, which nothing
verifies.

The tags must be there; a checkout without them fails.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

import griffe

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "scpn_phase_orchestrator"
SOURCES = f"src/{PACKAGE}"
RECORD = "tools/api_breaks.json"
#: The exit status of ``cargo semver-checks`` that found a break.
RUST_BROKEN = 100
_RUST_FINDING = re.compile(r"^--- (\w+) \w+: (.+) ---$", re.MULTILINE)
_RUST_PLACE = re.compile(r",?(?: previously)? in (?:file )?/.*:\d+$")


def _git(root: Path, *arguments: str) -> bytes:
    """Return what ``git`` prints in ``root``."""
    program = shutil.which("git")
    if program is None:
        raise SystemExit("FAIL: git is needed to compare with the last release")
    command = [program, "-C", str(root), *arguments]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout


def last_release(root: Path) -> str:
    """Return the newest release tag that the checkout contains.

    Parameters
    ----------
    root : Path
        The checkout, with its history.

    Returns
    -------
    str
        The tag.

    Raises
    ------
    SystemExit
        If the checkout contains no release tag.
    """
    listing = ("tag", "--merged", "HEAD", "--sort=-v:refname", "--list", "v[0-9]*")
    tags = _git(root, *listing).decode().split()
    if not tags:
        raise SystemExit("FAIL: no release tag found; fetch the history with its tags")
    return tags[0]


def _interface(sources: Path) -> griffe.Object | griffe.Alias:
    """Return the objects of the package below ``sources``, read without an import."""
    return griffe.load(
        PACKAGE,
        search_paths=[sources],
        try_relative_path=False,
        allow_inspection=False,
        resolve_aliases=True,
        resolve_external=False,
    )


def _line(change: griffe.Breakage) -> str:
    """Return a break as one line: the object, what happened, both values."""
    parameters = {
        value.name
        for value in (change.old_value, change.new_value)
        if isinstance(value, griffe.Parameter)
    }
    place = change.obj.path + "".join(f"({name})" for name in parameters)
    kind = change.kind.value
    text = change.explain(griffe.ExplanationStyle.MARKDOWN)
    return f"{place}: {kind}{text.partition(f'*{kind}*')[2]}"


def _withdrawn(
    old: griffe.Object | griffe.Alias, new: griffe.Object | griffe.Alias
) -> list[str]:
    """Return the names that a module still has and no longer exports.

    griffe takes such a name for present. Unnoticed here, it could be removed by the
    next release, and nothing would call that a break.
    """
    lines = []
    for name, before in old.members.items():
        now = new.members.get(name)
        if now is None or not before.is_public:
            continue
        if not now.is_public:
            lines.append(f"{before.path}: Public object is no longer exported")
        elif isinstance(before, griffe.Module) and isinstance(now, griffe.Module):
            lines += _withdrawn(before, now)
    return lines


def python_breaks(root: Path, tag: str) -> list[str]:
    """Return the incompatible changes of the Python interface since a release.

    Parameters
    ----------
    root : Path
        The checkout, with its history.
    tag : str
        The release tag to compare with.

    Returns
    -------
    list[str]
        One line for each break, sorted and without repetitions.
    """
    with tempfile.TemporaryDirectory() as folder:
        archive = io.BytesIO(_git(root, "archive", "--format=tar", tag, SOURCES))
        with tarfile.open(fileobj=archive) as released:
            released.extractall(folder, filter="data")
        old, new = _interface(Path(folder) / "src"), _interface(root / "src")
        found = {_line(change) for change in griffe.find_breaking_changes(old, new)}
        return sorted(found.union(_withdrawn(old, new)))


def rust_breaks(printed: str, status: int) -> list[str]:
    """Return the incompatible changes that ``cargo semver-checks`` found.

    Parameters
    ----------
    printed : str
        What the program wrote to its standard output.
    status : int
        Its exit status.

    Returns
    -------
    list[str]
        One line for each break, sorted and without repetitions.

    Raises
    ------
    ValueError
        If the program did not compare the crates, or its output cannot be read.
    """
    if status not in (0, RUST_BROKEN):
        raise ValueError(f"cargo semver-checks ended with status {status}")
    _, *parts = _RUST_FINDING.split(printed)
    found = set()
    for level, title, body in zip(parts[::3], parts[1::3], parts[2::3], strict=True):
        places = re.findall(r"^  (\S.*)$", body.partition("Failed in:\n")[2], re.M)
        if not places:
            raise ValueError(f"cargo semver-checks names no place for: {title}")
        if level == "failure":
            found |= {f"{_RUST_PLACE.sub('', place)}: {title}" for place in places}
    if bool(found) != (status == RUST_BROKEN):
        raise ValueError(f"cargo semver-checks: {len(found)} breaks, status {status}")
    return sorted(found)


def problems(root: Path, tag: str, language: str, found: Sequence[str]) -> list[str]:
    """Return what the record of the breaks since a release leaves open.

    Parameters
    ----------
    root : Path
        The checkout.
    tag : str
        The release tag that was compared with.
    language : str
        The list of the record, ``python`` or ``rust``.
    found : Sequence[str]
        The breaks that are there.

    Returns
    -------
    list[str]
        One line for each break without a record, record without a break, record
        without a reason, and for a version that such breaks do not allow.
    """
    record = json.loads((root / RECORD).read_text("utf-8"))
    groups = record.get(tag, {}).get(language, [])
    recorded = [line for group in groups for line in group["breaks"]]
    result = [f"not recorded: {line}" for line in found if line not in recorded]
    result += [
        f"recorded, but not there: {line}" for line in recorded if line not in found
    ]
    result += [
        f"recorded without a reason: {group['breaks']}"
        for group in groups
        if not group["reason"].strip()
    ]
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
    released, version = tag.removeprefix("v"), project["version"]
    major = released.partition(".")[0]
    if found and version != released and version.partition(".")[0] == major:
        needed = f"{int(major) + 1}.0.0"
        result.append(f"{version} breaks the interface of {tag}; it must be {needed}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the interface with the last release and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        The options; those of the process by default.

    Returns
    -------
    int
        0 when the record equals the breaks, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="the repository")
    parser.add_argument(
        "--print-release", action="store_true", help="print the last release tag only"
    )
    parser.add_argument(
        "--rust",
        type=Path,
        metavar="FILE",
        help="check the Rust crates from this standard output of cargo semver-checks",
    )
    parser.add_argument(
        "--status", type=int, default=0, help="the exit status that belongs to --rust"
    )
    options = parser.parse_args(argv)
    root = options.root
    tag = last_release(root)
    if options.print_release:
        print(tag)
        return 0
    language = "python" if options.rust is None else "rust"
    try:
        found = (
            python_breaks(root, tag)
            if options.rust is None
            else rust_breaks(options.rust.read_text("utf-8"), options.status)
        )
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    open_points = problems(root, tag, language, found)
    for problem in open_points:
        print(f"FAIL: {problem}")
    if open_points:
        print(
            f"The {language} breaks since {tag} and their reasons belong in {RECORD}."
        )
        return 1
    print(f"OK: {len(found)} {language} breaks since {tag}, each with its reason")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
