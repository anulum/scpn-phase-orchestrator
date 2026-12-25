#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for check_kernel_version.py

"""``tools/check_kernel_version.py`` run in small repositories with release tags."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_kernel_version.py"
FFI = "spo-kernel/crates/spo-ffi"
ENGINE = "spo-kernel/crates/spo-engine"
FILES = {
    "pyproject.toml": """[project.optional-dependencies]
rust = ["spo-kernel>=0.5.0"]
""",
    f"{FFI}/pyproject.toml": """[project]
name = "spo-kernel"
version = "0.5.0"
""",
    f"{FFI}/Cargo.toml": """[dependencies]
spo-engine = { path = "../spo-engine" }
numpy = { workspace = true }
serde = "1"
""",
    f"{FFI}/src/lib.rs": "// bindings\n",
    f"{ENGINE}/Cargo.toml": """[dependencies]
spo-ffi = { path = "../spo-ffi" }
""",
    f"{ENGINE}/src/lib.rs": "// engine\n",
    "spo-kernel/crates/spo-wasm/src/lib.rs": "// not part of the wheel\n",
    "spo-kernel/Cargo.lock": """[[package]]
name = "spo-engine"
version = "1.0.0"

[[package]]
name = "serde"
version = "1.0.1"
source = "registry"
""",
}


def _git(root: Path, *arguments: str) -> None:
    """Run git in ``root`` with an author of its own."""
    program = shutil.which("git")
    assert program is not None
    author = ["-c", "user.name=Test", "-c", "user.email=test@example.org"]
    subprocess.run(
        [program, "-C", str(root), *author, *arguments], check=True, capture_output=True
    )


def _commit(root: Path, files: dict[str, str], tag: str | None = None) -> None:
    """Write ``files``, commit them and set ``tag``."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "--quiet", "--allow-empty", "--message", "change")
    if tag is not None:
        _git(root, "tag", tag)


def _replaced(name: str, old: str, new: str) -> dict[str, str]:
    """Return the first text of the file ``name`` with ``old`` replaced."""
    assert old in FILES[name]
    return {name: FILES[name].replace(old, new)}


def _check(root: Path, env: dict[str, str] | None = None) -> tuple[int, str]:
    """Return the exit status and the output of the script in ``root``."""
    run = subprocess.run(
        [sys.executable, str(root / "tools" / SCRIPT.name)],
        env=env,
        capture_output=True,
        encoding="utf-8",
    )
    return run.returncode, run.stdout + run.stderr


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """Return a repository whose tags v0.9.0 and v1.0.0 came before and with 0.5.0."""
    _git(tmp_path, "init", "--quiet")
    _commit(tmp_path, {"tools/" + SCRIPT.name: SCRIPT.read_text("utf-8")}, "v0.8.0")
    older = _replaced(f"{FFI}/pyproject.toml", "0.5.0", "0.4.0")
    _commit(tmp_path, FILES | older, "v0.9.0")
    _commit(tmp_path, FILES | {f"{ENGINE}/src/lib.rs": "// new engine\n"}, "v1.0.0")
    return tmp_path


def test_an_unchanged_kernel_keeps_its_version(root: Path) -> None:
    changes = _replaced("spo-kernel/Cargo.lock", "1.0.0", "1.1.0")
    changes["spo-kernel/crates/spo-wasm/src/lib.rs"] = "// changed\n"
    changes["README.md"] = "changed\n"
    _commit(root, changes, "v1.1.0")
    assert _check(root) == (0, "OK: the kernel's version stands for its sources\n")


@pytest.mark.parametrize(
    "change",
    [
        {f"{FFI}/src/lib.rs": "// changed\n"},
        {f"{ENGINE}/src/lib.rs": "// changed\n"},
        {f"{ENGINE}/src/added.rs": "// added\n"},
        _replaced(f"{FFI}/Cargo.toml", '"1"', '"1.0"'),
        _replaced("spo-kernel/Cargo.lock", "1.0.1", "1.0.2"),
    ],
    ids=["bindings", "engine", "added", "manifest", "lock"],
)
def test_a_changed_kernel_needs_a_new_version(
    root: Path, change: dict[str, str]
) -> None:
    _commit(root, change)
    status, printed = _check(root)
    assert status == 1
    assert "spo-kernel 0.5.0 was published with v1.0.0" in printed
    assert f"changed since: {next(iter(change))}; give" in printed

    # a release under the same version does not make the change a published one
    _git(root, "tag", "v1.1.0")
    assert _check(root) == (status, printed)

    newer = _replaced(f"{FFI}/pyproject.toml", "0.5.0", "0.5.1")
    _commit(root, newer | _replaced("pyproject.toml", "0.5.0", "0.5.1"), "v1.2.0")
    assert _check(root)[0] == 0


def test_the_extra_asks_for_the_current_kernel(root: Path) -> None:
    _commit(root, _replaced(f"{FFI}/pyproject.toml", "0.5.0", "0.5.1"))
    asked = "the rust extra asks for ['spo-kernel>=0.5.0'], not for spo-kernel>=0.5.1"
    assert _check(root) == (1, f"FAIL: {asked}\n")


def test_a_checkout_without_tags_is_refused(tmp_path: Path) -> None:
    _git(tmp_path, "init", "--quiet")
    _commit(tmp_path, FILES | {"tools/" + SCRIPT.name: SCRIPT.read_text("utf-8")})
    said = "FAIL: no release tag found; fetch the history with its tags\n"
    assert _check(tmp_path) == (1, said)


def test_a_machine_without_git_is_refused(root: Path) -> None:
    said = "FAIL: git is needed to compare the kernel with its release\n"
    assert _check(root, env=os.environ | {"PATH": str(root)}) == (1, said)
