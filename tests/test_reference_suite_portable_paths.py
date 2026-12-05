# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Portable paths in published benchmark records


"""Published benchmark records must not carry workstation paths."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path, PureWindowsPath

import pytest

from benchmarks.reference_suite import (
    REPOSITORY_ROOT,
    build_benchmark_metadata,
    portable_executable,
    portable_record,
    portable_text,
    write_reference_suite,
)

REPOSITORY = Path(__file__).resolve().parents[1]
PUBLISHED_RECORDS = (
    "docs/reference/data/*.json",
    "benchmarks/results/*.json",
    "docs/galleries/*.md",
)
# An absolute path under a per-user or mounted-volume directory names a workstation.
WORKSTATION_PATH = re.compile(r"(?<![\w.])/(?:home|media|mnt|Users)/[^\s\"'`/]+/")


def test_portable_executable_is_repository_relative_inside_the_repository() -> None:
    """An interpreter in the repository is recorded relative to its root."""
    root = Path("/work/checkout")
    assert (
        portable_executable("/work/checkout/.venv/bin/python", root=root)
        == ".venv/bin/python"
    )


def test_portable_executable_keeps_only_the_name_outside_the_repository() -> None:
    """Any other interpreter is recorded by its file name only."""
    root = Path("/work/checkout")
    assert (
        portable_executable("/opt/python/3.12/bin/python3.12", root=root)
        == "python3.12"
    )


def test_metadata_records_no_absolute_interpreter_path() -> None:
    """The snapshot metadata records the running interpreter portably."""
    executable = build_benchmark_metadata(snapshot_date="2026-12-04")["executable"]
    assert executable == portable_executable(sys.executable)
    assert not Path(executable).is_absolute()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/work/checkout/src/module.py", "src/module.py"),
        ("/work/checkout", "."),
        ("cwd=/work/checkout; done", "cwd=.; done"),
        ("/work/checkout/src:/work/checkout", "src:."),
        ("/work/checkout-other/file", "/work/checkout-other/file"),
        ("/work/checkout.bak/file", "/work/checkout.bak/file"),
        ("no path at all", "no path at all"),
    ],
)
def test_portable_text_rewrites_only_repository_paths(text: str, expected: str) -> None:
    """Only the repository root and paths below it are rewritten."""
    assert portable_text(text, root=Path("/work/checkout")) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"C:\work\checkout\src\module.py", r"src\module.py"),
        (r"C:\work\checkout/.venv/bin/python", ".venv/bin/python"),
        ("C:/work/checkout/.venv/Scripts/python.exe", ".venv/Scripts/python.exe"),
        (r"cwd=C:\work\checkout; done", "cwd=.; done"),
        ("C:/work/checkout", "."),
        (r"C:\work\checkout-other\file", r"C:\work\checkout-other\file"),
        ("C:/work/checkout.bak/file", "C:/work/checkout.bak/file"),
    ],
    ids=["native", "mixed", "forward", "bare", "forward-bare", "sibling", "suffix"],
)
def test_portable_text_reads_a_windows_root_in_either_spelling(
    text: str, expected: str
) -> None:
    """A Windows root is matched with backslashes or forward slashes."""
    assert portable_text(text, root=PureWindowsPath(r"C:\work\checkout")) == expected


def test_portable_record_rewrites_every_nested_string_and_nothing_else() -> None:
    """Strings at any depth are rewritten; keys, numbers and flags are kept."""
    record = {
        "/work/checkout/key": "/work/checkout/value",
        "nested": [
            {"path": "/work/checkout/a.py", "n": 3, "x": 0.25, "ok": True, "none": None}
        ],
        "embedded_json": json.dumps({"path": "/work/checkout/b.so"}),
    }
    assert portable_record(record, root=Path("/work/checkout")) == {
        "/work/checkout/key": "value",
        "nested": [{"path": "a.py", "n": 3, "x": 0.25, "ok": True, "none": None}],
        "embedded_json": json.dumps({"path": "b.so"}),
    }


def test_write_reference_suite_writes_portable_paths(tmp_path: Path) -> None:
    """The snapshot writer creates its directory and records portable paths."""
    root = tmp_path / "checkout"
    target = tmp_path / "out" / "reference_suite.json"
    results = {
        "metadata": {"executable": f"{root}/.venv/bin/python"},
        "benchmarks": {"k": {"cwd": str(root)}},
    }
    assert write_reference_suite(results, target, root=root) == target
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "metadata": {"executable": ".venv/bin/python"},
        "benchmarks": {"k": {"cwd": "."}},
    }


def test_repository_root_is_the_checkout() -> None:
    """The writer's default root is this repository."""
    assert REPOSITORY_ROOT == REPOSITORY


@pytest.mark.parametrize("pattern", PUBLISHED_RECORDS)
def test_published_records_carry_no_workstation_path(pattern: str) -> None:
    """No published benchmark record or gallery names a workstation path."""
    files = sorted(REPOSITORY.glob(pattern))
    assert files
    offending = {
        str(path.relative_to(REPOSITORY)): match.group(0)
        for path in files
        if (match := WORKSTATION_PATH.search(path.read_text(encoding="utf-8")))
    }
    assert offending == {}


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("/home/someone/x", True),
        ('"/media/someone/disk/x"', True),
        ("/mnt/data/x", True),
        ("/Users/someone/x", True),
        ("/opt/prism/bin/prism", False),
        ("src/home/notes.md", False),
        (".venv/bin/python", False),
        ("<evidence-archive>/run.json", False),
    ],
)
def test_workstation_path_pattern(text: str, flagged: bool) -> None:
    """The guard flags per-user and mounted-volume absolute paths only."""
    assert bool(WORKSTATION_PATH.search(text)) is flagged
