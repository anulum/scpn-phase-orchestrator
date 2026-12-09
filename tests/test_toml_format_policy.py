# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — TOML formatting policy tests

"""Every hand-written TOML file stays toml-sort formatted.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring: the hook checks the TOML file type with the shared toml-sort settings,
it skips only the lock files that Cargo writes, and the tool comes from the
hash-locked lock that the workflow installs.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_CARGO_LOCKS = ("spo-kernel/Cargo.lock", "tests/native_output_fixture/Cargo.lock")


def _hook() -> dict[str, Any]:
    """Return the toml-sort hook entry of the pre-commit configuration."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "toml-sort"
    ]
    assert len(hooks) == 1
    hook = hooks[0]
    assert isinstance(hook, dict)
    return hook


def test_hook_checks_toml_with_the_shared_settings() -> None:
    """The hook runs in check mode with the settings shared across repositories."""
    hook = _hook()
    assert hook["entry"] == (
        "toml-sort --check --no-sort-tables --spaces-indent-inline-array 4"
        " --trailing-comma-inline-array"
    )
    assert hook["types"] == ["toml"]
    assert "files" not in hook


def test_exclusions_are_exactly_the_cargo_lock_files() -> None:
    """The exclusion matches Cargo's lock files and no other tracked file."""
    pattern = re.compile(_hook()["exclude"])
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", "*.toml", "Cargo.lock", "*/Cargo.lock"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    tracked = [name for name in listed.split("\0") if name]
    excluded = sorted(path for path in tracked if pattern.fullmatch(path))
    assert excluded == sorted(_CARGO_LOCKS)


def test_toml_sort_comes_from_the_hash_locked_tool_lock() -> None:
    """The workflow installs the tool lock, which pins toml-sort by version and hash."""
    lock = (ROOT / "requirements/precommit-tools.txt").read_text(encoding="utf-8")
    assert re.search(
        r"^toml-sort==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        lock,
        re.MULTILINE,
    )
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert "-r requirements/precommit-tools.txt" in workflow
