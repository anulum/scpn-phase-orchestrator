# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for tools/preflight.py

"""The local preflight: which gates it selects, and what a run of gates reports."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tools.preflight import (
    BRANCH_COVERAGE_GATE,
    PYTEST_HEAVY_IGNORES,
    ROOT,
    main,
    run_gate,
    run_gates,
    select_gates,
)


def _python(code: str) -> list[str]:
    """Return the command that runs a line of Python."""
    return [sys.executable, "-c", code]


# ---------------------------------------------------------------------
# One gate
# ---------------------------------------------------------------------


def test_a_command_that_succeeds_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_gate("quiet", _python("print('not shown')"), tmp_path) is True
    assert re.fullmatch(r"  PASS  quiet \(\d+\.\ds\)\n", capsys.readouterr().out)


def test_a_failure_shows_the_last_ten_lines_of_both_streams(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = (
        "import sys\n"
        "for i in range(40): print('out', i); print('err', i, file=sys.stderr)\n"
        "sys.exit(3)"
    )
    assert run_gate("loud", _python(code), tmp_path) is False
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"  FAIL  loud \(\d+\.\ds\)", lines[0])
    assert [line.strip() for line in lines[1:]] == [
        f"{stream} {i}" for stream in ("out", "err") for i in range(30, 40)
    ]


def test_a_silent_failure_prints_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_gate("silent", _python("raise SystemExit(7)"), tmp_path) is False
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_a_command_runs_in_its_folder(tmp_path: Path) -> None:
    code = "import pathlib; pathlib.Path('here').write_text('1')"
    assert run_gate("folder", _python(code), tmp_path) is True
    assert (tmp_path / "here").read_text(encoding="utf-8") == "1"


@pytest.mark.parametrize("inherited", ["", "inherited"])
def test_only_pytest_gets_the_sources_on_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inherited: str
) -> None:
    monkeypatch.setenv("PYTHONPATH", inherited)
    code = (
        "import os, pathlib, sys;"
        "pathlib.Path(sys.argv[1]).write_text(os.environ['PYTHONPATH'])"
    )
    assert run_gate("other", [*_python(code), "other"], tmp_path) is True
    assert run_gate("tests", [*_python(code), "pytest"], tmp_path) is True
    source = str((ROOT / "src").resolve())
    expected = os.pathsep.join([source, *([inherited] if inherited else [])])
    assert (tmp_path / "other").read_text(encoding="utf-8") == inherited
    assert (tmp_path / "pytest").read_text(encoding="utf-8") == expected


# ---------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------


def test_a_run_whose_gates_pass_is_clear(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gates = [(name, _python("pass"), tmp_path) for name in ("first", "second")]
    assert run_gates(gates) == 0
    out = capsys.readouterr().out
    assert out.startswith("preflight: 2 gates\n")
    assert re.findall(r"PASS  (\w+)", out) == ["first", "second"]
    assert "ALL CLEAR: ready to push" in out


def test_the_first_failure_ends_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    after = "import pathlib; pathlib.Path('ran').touch()"
    gates = [
        ("good", _python("pass"), tmp_path),
        ("bad", _python("raise SystemExit('boom')"), tmp_path),
        ("after", _python(after), tmp_path),
    ]
    assert run_gates(gates) == 1
    out = capsys.readouterr().out
    assert "        boom\n" in out
    assert "BLOCKED: bad (" in out
    assert "ALL CLEAR" not in out
    assert not (tmp_path / "ran").exists()


# ---------------------------------------------------------------------
# The selection
# ---------------------------------------------------------------------

_PYTHON = [
    "pre-commit",
    "tracked-ignored",
    "ndarray-hygiene",
    "ruff check",
    "ruff format",
    "version-sync",
    "kernel-version",
    "api-compatibility",
    "mypy",
    "product-boundaries",
    "module-linkage",
    "ci-workflow-modularity",
    "pytest",
    "bandit",
]
_RUST = ["cargo fmt", "cargo clippy", "cargo test"]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, [*_PYTHON, *_RUST]),
        ({"rust": False}, _PYTHON),
        ({"tests": False, "rust": False}, [n for n in _PYTHON if n != "pytest"]),
        (
            {"coverage": True},
            [*_PYTHON, *_RUST, "coverage (pytest)", "coverage (guard)"],
        ),
        (
            {"branch_coverage": True, "rust": False},
            [*_PYTHON, "branch coverage (pytest)", "branch coverage (guard)"],
        ),
    ],
)
def test_the_options_select_the_gates_in_order(
    options: dict[str, bool], expected: list[str]
) -> None:
    assert [name for name, _, _ in select_gates(**options)] == expected


def test_a_selection_leaves_the_next_one_alone() -> None:
    select_gates(coverage=True, branch_coverage=True)
    assert len(select_gates()) == len(_PYTHON) + len(_RUST)


def test_every_file_that_a_gate_names_exists() -> None:
    gates = select_gates(coverage=True, branch_coverage=True)
    named = {
        folder / word
        for _, command, folder in gates
        for word in command
        if word.startswith(("tools/", "tests/", "src/"))
    }
    assert ROOT / "tools" / "coverage_guard_branch_thresholds.json" in named
    assert sorted(str(path) for path in named if not path.exists()) == []
    assert all(folder.is_dir() for _, _, folder in gates)


def test_every_ignored_test_file_exists() -> None:
    patterns = [option.partition("=")[2] for option in PYTEST_HEAVY_IGNORES]
    assert [p for p in patterns if not list(ROOT.glob(p))] == []


def test_the_branch_lane_leaves_out_performance_tests() -> None:
    _, command, _ = BRANCH_COVERAGE_GATE
    marker = command[
        command.index("not slow and not performance and not native_runtime") - 1
    ]
    assert marker == "-m"
    assert command[command.index("-k") + 1] == "not performance"
    assert "--cov-branch" in command


# ---------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------


def test_a_machine_without_the_tools_is_blocked(tmp_path: Path) -> None:
    """The whole command, with nothing in ``PATH``: its first gate cannot start."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "preflight.py"), "--no-tests"],
        env={**os.environ, "PATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    lines = result.stdout.splitlines()
    assert lines[:2] == [
        "preflight: no cargo, the Rust gates are left out",
        f"preflight: {len(_PYTHON) - 1} gates",
    ]
    assert lines[3] == "  FAIL  pre-commit (did not start)"
    assert lines[4].startswith("        pre-commit: ")
    assert lines[-1].startswith("BLOCKED: pre-commit (")


@pytest.mark.parametrize("option", ["--no-test", "--cov", "tests/"])
def test_an_unknown_option_is_refused_before_a_gate_runs(option: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "preflight.py"), option],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert f"unrecognized arguments: {option}" in result.stderr


def test_the_help_names_every_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as end:
        main(["--help"])
    assert end.value.code == 0
    out = capsys.readouterr().out
    assert set(re.findall(r"--[a-z-]+", out)) == {
        "--help",
        "--no-tests",
        "--coverage",
        "--branch-coverage",
    }
