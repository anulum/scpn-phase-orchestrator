# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tracked ignored file guard tests

"""The tracked-ignored check, run as a command in real Git repositories."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_tracked_ignored.py"
GIT = shutil.which("git")

pytestmark = pytest.mark.skipif(GIT is None, reason="git not installed")


def _environment(folder: Path) -> dict[str, str]:
    """Return an environment in which Git sees nothing outside ``folder``."""
    kept = {name: value for name, value in os.environ.items() if name[:4] != "GIT_"}
    return {
        **kept,
        "GIT_CEILING_DIRECTORIES": str(folder.parent),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "LC_ALL": "C",
    }


def _tree(folder: Path) -> Path:
    """Copy the check into a folder that ignores ``private/``."""
    (folder / "tools").mkdir()
    shutil.copy(TOOL, folder / "tools" / TOOL.name)
    (folder / ".gitignore").write_text("private/\n", encoding="utf-8")
    (folder / "private").mkdir()
    (folder / "private" / "note.md").write_text("local only\n", encoding="utf-8")
    return folder


def _git(folder: Path, *arguments: str) -> None:
    assert GIT is not None
    subprocess.run(
        [GIT, *arguments], cwd=folder, env=_environment(folder), check=True, timeout=60
    )


def _check(folder: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(folder / "tools" / TOOL.name)],
        env={**_environment(folder), **variables},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_an_ignored_file_outside_the_index_passes(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    _git(tree, "init", "--quiet")
    _git(tree, "add", ".gitignore", "tools")
    result = _check(tree)
    assert result.returncode == 0
    assert result.stdout == "OK: no ignored files are tracked\n"


def test_an_ignored_file_in_the_index_fails_and_is_named(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    _git(tree, "init", "--quiet")
    _git(tree, "add", "--force", ".gitignore", "tools", "private/note.md")
    result = _check(tree)
    assert result.returncode == 1
    lines = result.stdout.splitlines()
    assert lines[0] == "FAIL: ignored files are tracked by Git"
    assert [line for line in lines if line.startswith("  ")] == ["  private/note.md"]
    assert "git rm --cached" in result.stdout


def test_a_folder_that_is_no_repository_fails(tmp_path: Path) -> None:
    result = _check(_tree(tmp_path))
    assert result.returncode == 1
    assert "could not inspect tracked ignored files: fatal: not a git" in result.stdout


def test_a_machine_without_git_fails(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    tree = tmp_path / "tree"
    tree.mkdir()
    result = _check(_tree(tree), PATH=str(empty))
    assert result.returncode == 1
    assert result.stdout.rstrip().endswith("ignored files: git not found")
