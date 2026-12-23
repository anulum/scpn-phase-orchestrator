# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the secret check of the pre-push hook

"""Run ``.githooks/pre-push`` in throwaway repositories with a real change.

The change is larger than a pipe holds, and the key is in its first line. A
check that stops reading at the first hit ends the commands before it, so the
hook must read the whole change to report the hit.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"
FILLER = "".join(f"line {number} of an ordinary change\n" for number in range(20_000))


def _run(
    repo: Path, *command: str, stdin: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run a command in ``repo``, away from the user's Git configuration."""
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "Hook Test",
        "GIT_AUTHOR_EMAIL": "hook@example.invalid",
        "GIT_COMMITTER_NAME": "Hook Test",
        "GIT_COMMITTER_EMAIL": "hook@example.invalid",
    }
    return subprocess.run(
        command,
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )


def _push_input(repo: Path, content: str) -> str:
    """Commit the hook, then ``content``; return Git's input for that push."""
    for name in (".githooks/pre-push", "tools/check_push_private_paths.sh"):
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for folder in ("src", "tests"):
        (repo / folder).mkdir()
    heads = []
    for text in ("first\n", content):
        (repo / "change.txt").write_text(text, encoding="utf-8")
        for command in (("add", "--all"), ("commit", "--quiet", "-m", "change")):
            done = _run(repo, "git", *command)
            assert done.returncode == 0, done.stderr
        heads.append(_run(repo, "git", "rev-parse", "HEAD").stdout.strip())
    return f"refs/heads/main {heads[1]} refs/heads/main {heads[0]}\n"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return an empty repository on the branch ``main``."""
    done = _run(tmp_path, "git", "init", "--quiet", "--initial-branch=main")
    assert done.returncode == 0, done.stderr
    return tmp_path


def test_key_at_the_start_of_a_large_change_is_refused(repo: Path) -> None:
    """A key in the first line stops the push, whatever follows it."""
    pushed = _push_input(repo, f"{KEY}\n{FILLER}")
    done = _run(repo, "bash", ".githooks/pre-push", "origin", "url", stdin=pushed)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "possible secret in the outgoing diff" in done.stderr


def test_large_change_without_a_key_passes(repo: Path) -> None:
    """The same change without the key goes through every check of the hook."""
    pushed = _push_input(repo, FILLER)
    done = _run(repo, "bash", ".githooks/pre-push", "origin", "url", stdin=pushed)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "cheap checks passed" in done.stdout
