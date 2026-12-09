# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Shell static analysis policy tests

"""Every tracked shell script stays under a pinned ShellCheck hook.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring that keeps shell scripts checked:

- the ShellCheck hook comes from an immutable commit, not a movable tag;
- the hook carries no file filter that could drop a script from the check;
- each shell script in the repository has a shell shebang, so ShellCheck
  identifies it by type and not only by its suffix.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_REPOSITORY = "https://github.com/shellcheck-py/shellcheck-py"
_FROZEN = re.compile(r"[0-9a-f]{40}")


def _shellcheck_repository() -> dict[str, Any]:
    """Return the pre-commit repository entry that provides ShellCheck."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    entries = [repo for repo in config["repos"] if repo["repo"] == _REPOSITORY]
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, dict)
    return entry


def _tracked_shell_scripts() -> list[str]:
    """Return the tracked files with a shell suffix."""
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", "*.sh", "*.bash"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return sorted(name for name in listed.split("\0") if name)


def test_shellcheck_hook_is_pinned_to_a_commit() -> None:
    """A frozen commit pins the hook and the ShellCheck binary it installs."""
    entry = _shellcheck_repository()
    assert _FROZEN.fullmatch(str(entry["rev"]))
    assert [hook["id"] for hook in entry["hooks"]] == ["shellcheck"]


def test_shellcheck_hook_checks_every_shell_file() -> None:
    """No file filter narrows the hook below its default shell type."""
    (hook,) = _shellcheck_repository()["hooks"]
    assert set(hook) == {"id"}


def test_every_tracked_shell_script_declares_a_shell() -> None:
    """Each script starts with a shell shebang that ShellCheck can identify."""
    scripts = _tracked_shell_scripts()
    assert scripts
    for name in scripts:
        first = (ROOT / name).read_text(encoding="utf-8").splitlines()[0]
        assert re.fullmatch(r"#!\s*(/usr/bin/env\s+)?(/bin/)?(ba)?sh\b.*", first), name
