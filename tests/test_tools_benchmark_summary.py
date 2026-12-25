# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for tools/benchmark_summary.py

"""The benchmark summary, run as a command over a folder of short scripts."""

from __future__ import annotations

import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "benchmark_summary.py"
BENCHMARKS: tuple[tuple[str, str], ...] = runpy.run_path(str(TOOL))["BENCHMARKS"]

#: Prints what the summary decides about the process of a benchmark.
REPORT = """\
import os, pathlib, sys
print(pathlib.Path(__file__).name, sys.executable, os.getcwd(), sep="|")
print("path", os.environ["PYTHONPATH"])
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A repository with the summary and one short script for every benchmark."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "benchmarks").mkdir()
    shutil.copy(TOOL, tmp_path / "tools" / TOOL.name)
    for _, script in BENCHMARKS:
        (tmp_path / "benchmarks" / script).write_text(REPORT, encoding="utf-8")
    return tmp_path


def _summary(tree: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    """Run the summary from another folder and without a ``python`` in ``PATH``."""
    elsewhere = tree / "elsewhere"
    elsewhere.mkdir()
    kept = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, str(tree / "tools" / TOOL.name)],
        cwd=elsewhere,
        env={**kept, "PATH": str(elsewhere), "PYTHONUTF8": "1", **variables},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def test_every_listed_script_exists() -> None:
    scripts = [script for _, script in BENCHMARKS]
    assert len(set(scripts)) == len(scripts) == 9
    assert [s for s in scripts if not (ROOT / "benchmarks" / s).is_file()] == []


def test_every_script_runs_with_this_interpreter_from_the_root(tree: Path) -> None:
    result = _summary(tree)
    assert result.returncode == 0, result.stderr
    assert re.findall(r"^Running (.*)\.\.\.$", result.stdout, re.M) == [
        title for title, _ in BENCHMARKS
    ]
    seen = [line.split("|") for line in result.stdout.splitlines() if "|" in line]
    assert [line[0] for line in seen] == [script for _, script in BENCHMARKS]
    assert {line[1] for line in seen} == {sys.executable}
    assert {Path(line[2]).resolve() for line in seen} == {tree.resolve()}
    assert len(re.findall(r"^\(\d+\.\d s\)$", result.stdout, re.M)) == 9


@pytest.mark.parametrize("inherited", ["", "inherited"])
def test_the_sources_come_first_on_the_path(tree: Path, inherited: str) -> None:
    result = _summary(tree, PYTHONPATH=inherited)
    expected = [str(tree.resolve() / "src"), *([inherited] if inherited else [])]
    found = re.findall(r"^path (.*)$", result.stdout, re.M)
    assert found == [os.pathsep.join(expected)] * 9


def test_a_failure_is_reported_and_the_others_still_run(tree: Path) -> None:
    broken = tree / "benchmarks" / BENCHMARKS[1][1]
    broken.write_text("raise SystemExit('no such engine')\n", encoding="utf-8")
    (tree / "benchmarks" / BENCHMARKS[4][1]).unlink()
    result = _summary(tree)
    assert result.returncode == 1
    assert "Error (exit 1): no such engine\n" in result.stdout
    assert re.search(rf"^Error \(exit 2\): .*{BENCHMARKS[4][1]}", result.stdout, re.M)
    assert sum("|" in line for line in result.stdout.splitlines()) == 7


def test_an_output_that_begins_with_error_is_no_failure(tree: Path) -> None:
    script = tree / "benchmarks" / BENCHMARKS[0][1]
    script.write_text("print('Error norm 1e-9')\n", encoding="utf-8")
    result = _summary(tree)
    assert result.returncode == 0
    assert "\nError norm 1e-9\n" in result.stdout


def test_the_stuart_landau_benchmark_runs(capsys: pytest.CaptureFixture[str]) -> None:
    script = runpy.run_path(str(ROOT / "benchmarks" / "sl_benchmark.py"))
    script["run_sl_bench"](n=8, n_steps=2)
    line = r"Stuart-Landau Engine \(N=8\): \d+\.\d steps/s, R=0\.\d{4}\n"
    assert re.fullmatch(line, capsys.readouterr().out)
