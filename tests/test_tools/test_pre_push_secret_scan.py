# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the secret check of the pre-push hook

"""Push real changes through ``.githooks/pre-push`` to a repository on disk.

Git starts the hook and writes its input, as in every push of a user, on each
platform. The change is larger than a pipe holds, and the key is in its first
line. A check that stops reading at the first hit ends the commands before it,
so the hook must read the whole change to report the hit.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GIT = shutil.which("git")
KEY = "-----BEGIN RSA " + "PRIVATE KEY-----"
FILLER = "".join(f"line {number} of an ordinary change\n" for number in range(20_000))


def _git(
    repo: Path, *arguments: str, full: str = "0"
) -> subprocess.CompletedProcess[str]:
    """Run Git in ``repo``, away from the user's configuration."""
    assert GIT is not None, "git is required by these tests"
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "Hook Test",
        "GIT_AUTHOR_EMAIL": "hook@example.invalid",
        "GIT_COMMITTER_NAME": "Hook Test",
        "GIT_COMMITTER_EMAIL": "hook@example.invalid",
        "LC_ALL": "C.UTF-8",
        "SPO_PREPUSH_FULL": full,
        "SPO_VENV": sys.prefix,
    }
    return subprocess.run(
        [GIT, *arguments],
        cwd=repo,
        capture_output=True,
        encoding="utf-8",
        check=False,
        env=environment,
    )


def _read(repo: Path, *arguments: str) -> str:
    """Return what a Git command prints; the command must succeed."""
    done = _git(repo, *arguments)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout.strip()


def _commit(repo: Path, content: str) -> str:
    """Commit ``content`` as ``change.txt`` and return the commit."""
    (repo / "change.txt").write_text(content, encoding="utf-8", newline="\n")
    _read(repo, "add", "--all")
    _read(repo, "commit", "--quiet", "-m", "change")
    return _read(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a repository with one published commit and the hooks installed."""
    work = tmp_path / "work"
    work.mkdir()
    _read(tmp_path, "init", "--quiet", "--bare", "--initial-branch=main", "origin.git")
    _read(work, "init", "--quiet", "--initial-branch=main")
    _read(work, "remote", "add", "origin", "../origin.git")
    for name in (".githooks/pre-push", "tools/check_push_private_paths.sh"):
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for folder in ("src", "tests"):
        (work / folder).mkdir()
    _commit(work, "first\n")
    _read(work, "push", "--quiet", "origin", "main")
    _read(work, "config", "core.hooksPath", ".githooks")
    return work


def test_key_at_the_start_of_a_large_change_is_refused(repo: Path) -> None:
    """A key in the first line stops the push, whatever follows it."""
    published = _read(repo, "rev-parse", "HEAD")
    _commit(repo, f"{KEY}\n{FILLER}")
    done = _git(repo, "push", "origin", "main")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "possible secret in the outgoing diff" in done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == published


def test_full_preflight_does_not_replace_the_scan(repo: Path) -> None:
    """The scan runs first, also when the push asks for the full preflight."""
    published = _read(repo, "rev-parse", "HEAD")
    _commit(repo, f"{KEY}\n")
    done = _git(repo, "push", "origin", "main", full="1")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "possible secret in the outgoing diff" in done.stderr
    assert "running full preflight" not in done.stdout + done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == published


def test_failing_full_preflight_stops_the_push(repo: Path) -> None:
    """A clean change reaches the preflight, which this small repository lacks."""
    published = _read(repo, "rev-parse", "HEAD")
    _commit(repo, "second\n")
    done = _git(repo, "push", "origin", "main", full="1")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "running full preflight" in done.stdout + done.stderr
    assert "preflight.py" in done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == published


def test_large_change_without_a_key_passes(repo: Path) -> None:
    """The same change without the key goes through every check of the hook."""
    pushed = _commit(repo, FILLER)
    done = _git(repo, "push", "origin", "main")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "pre-push: checks passed" in done.stdout + done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == pushed


def test_key_that_a_later_commit_removes_is_refused(repo: Path) -> None:
    """The push publishes every commit, so a removed key is still published."""
    published = _read(repo, "rev-parse", "HEAD")
    _commit(repo, f"{KEY}\n")
    _commit(repo, "second\n")
    done = _git(repo, "push", "origin", "main")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "possible secret in the outgoing diff" in done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == published


def test_first_push_of_a_history_is_scanned(repo: Path) -> None:
    """Without a published commit to compare with, the whole history is read."""
    _read(repo.parent, "init", "--quiet", "--bare", "--initial-branch=main", "new.git")
    _commit(repo, f"{KEY}\n")
    _read(repo, "remote", "set-url", "origin", "../new.git")
    _read(repo, "update-ref", "-d", "refs/remotes/origin/main")
    done = _git(repo, "push", "origin", "main")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "possible secret in the outgoing diff" in done.stderr
    assert _git(repo.parent / "new.git", "rev-parse", "--verify", "main").returncode


def test_unreadable_range_is_refused(repo: Path) -> None:
    """A remote commit that this clone does not hold leaves nothing to compare."""
    other = repo.parent / "other"
    _read(repo.parent, "clone", "--quiet", "origin.git", "other")
    published = _commit(other, "from another clone\n")
    _read(other, "push", "--quiet", "origin", "main")
    _commit(repo, f"{KEY}\n")
    done = _git(repo, "push", "--force", "origin", "main")
    assert done.returncode != 0, done.stdout + done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == published


def test_key_beside_bytes_that_are_not_utf8_is_refused(repo: Path) -> None:
    """A Latin-1 character does not hide the key on its line."""
    published = _read(repo, "rev-parse", "HEAD")
    (repo / "latin.txt").write_bytes(KEY.encode() + b" \xa9 1996\n")
    _read(repo, "add", "--all")
    _read(repo, "commit", "--quiet", "-m", "change")
    done = _git(repo, "push", "origin", "main")
    assert done.returncode != 0, done.stdout + done.stderr
    assert "possible secret in the outgoing diff" in done.stderr
    assert _read(repo.parent / "origin.git", "rev-parse", "main") == published
