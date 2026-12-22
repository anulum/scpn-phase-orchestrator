# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Commit message text tests
"""The commit hooks accept what Git stores, however the message was written.

Every case is a real ``git commit`` in a scratch repository. It runs either the
tracked ``.githooks/commit-msg`` or the commands that ``.pre-commit-config.yaml``
gives to pre-commit for the same stage.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUBJECT = "feat(core): check publication scope"
AUTHORSHIP = "Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)"
TRAILERS = f"Seat: 01a268f6\n{AUTHORSHIP}\n"
MESSAGE = f"{SUBJECT}\n\nBody text.\n\n{TRAILERS}"
SCISSORS = "# ------------------------ >8 ------------------------"
TOOLS = [
    "check_commit_authorship.py",
    "check_commit_subject.py",
    "check_commit_trailers.py",
]


def _git(
    repo: Path, *args: str, editor: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run git in the scratch repository, away from the user's own settings."""
    git = shutil.which("git")
    assert git is not None
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environment |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    if editor is not None:
        environment["GIT_EDITOR"] = f'"{sys.executable}" "{editor}"'
    return subprocess.run(
        [git, "-c", "user.name=A", "-c", "user.email=a@example.invalid", *args],
        cwd=repo,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _pre_commit_commands() -> list[str]:
    """Return the commit-msg commands of the pre-commit configuration."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = [hook for repo in config["repos"] for hook in repo["hooks"]]
    entries = [
        [*shlex.split(hook["entry"]), *hook.get("args", [])]
        for hook in hooks
        if hook.get("stages") == ["commit-msg"]
    ]
    assert sorted(Path(entry[1]).name for entry in entries) == TOOLS
    assert {entry[0] for entry in entries} == {"python"}
    return [shlex.join([sys.executable, *entry[1:]]) for entry in entries]


@pytest.fixture(params=["tracked hook", "pre-commit commands"])
def repo(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Create a repository that checks messages by one of the two hook routes."""
    path = tmp_path / "repo"
    (path / "tools").mkdir(parents=True)
    for name in [*TOOLS, "commit_message_text.py"]:
        shutil.copy2(ROOT / "tools" / name, path / "tools" / name)
    hook = path / ".githooks" / "commit-msg"
    hook.parent.mkdir()
    if request.param == "tracked hook":
        shutil.copy2(ROOT / ".githooks" / "commit-msg", hook)
    else:
        commands = [f'{command} "$1"' for command in _pre_commit_commands()]
        script = "\n".join(["#!/usr/bin/env bash", "set -e", *commands, ""])
        hook.write_bytes(script.encode())
        hook.chmod(0o755)
    (path / "note.txt").write_text("text\n")
    for arguments in (
        ["init", "-q"],
        ["config", "core.hooksPath", ".githooks"],
        ["add", "note.txt"],
    ):
        assert _git(path, *arguments).returncode == 0
    return path


def _commit(repo: Path, text: str, *options: str) -> tuple[bool, str]:
    """Commit from an editor that types ``text`` above what Git put in the file."""
    editor = repo.parent / "editor.py"
    editor.write_text(
        "import pathlib, sys\n"
        "path = pathlib.Path(sys.argv[1])\n"
        f"path.write_bytes({text.encode()!r} + path.read_bytes())\n"
    )
    settings = [item for option in options[1:] for item in ("-c", option)]
    result = _git(repo, *settings, "commit", *options[:1], editor=editor)
    return result.returncode == 0, result.stdout + result.stderr


def _stored(repo: Path) -> str:
    """Return the last commit's message as Git stored it."""
    return _git(repo, "log", "-1", "--format=%B").stdout.removesuffix("\n")


@pytest.mark.parametrize(
    "options",
    [
        ("--quiet",),
        ("--verbose",),
        ("--verbose", "core.commentChar=;"),
        ("--quiet", "commit.verbose=2"),
    ],
)
def test_a_commit_written_in_an_editor_passes(
    repo: Path, options: tuple[str, ...]
) -> None:
    """Git's comment lines and the verbose diff below the trailers do not count."""
    accepted, output = _commit(repo, MESSAGE, *options)
    assert accepted, output
    assert _stored(repo) == MESSAGE


def test_the_verbose_diff_is_not_read_as_the_message(repo: Path) -> None:
    """A large diff that shows the authorship line does not count as text."""
    (repo / "note.txt").write_text(f"{AUTHORSHIP}\n" + "line\n" * 20_000)
    assert _git(repo, "add", "note.txt").returncode == 0
    accepted, output = _commit(repo, MESSAGE, "--verbose")
    assert accepted, output
    (repo / "note.txt").write_text(f"{AUTHORSHIP}\nlast\n" + "line\n" * 20_000)
    assert _git(repo, "add", "note.txt").returncode == 0
    accepted, output = _commit(repo, MESSAGE, "--verbose")
    assert accepted, output
    assert _stored(repo) == MESSAGE


def test_the_size_limit_applies_to_all_the_text_git_stores(tmp_path: Path) -> None:
    """A dropped comment line does not hide that the message is too large."""
    message = tmp_path / "COMMIT_EDITMSG"
    text = f"{SUBJECT}\n\n# note\n" + "word word word\n" * 5_600
    message.write_bytes(text.encode())
    script = str(ROOT / "tools" / "check_commit_subject.py")
    result = subprocess.run(
        [sys.executable, script, "--pattern=^feat", "--json", "--commit-hook", message],
        env={**os.environ, "GIT_EDITOR": "vi"},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 2
    assert "message_too_large" in result.stdout


def test_a_verbose_submodule_diff_is_dropped(repo: Path) -> None:
    """With ``diff.submodule=log`` Git starts the diff with another word."""
    gitlink = f"160000,{'1' * 40},a-module"
    result = _git(repo, "update-index", "--add", "--cacheinfo", gitlink)
    assert result.returncode == 0, result.stderr
    accepted, output = _commit(repo, MESSAGE, "--verbose", "diff.submodule=log")
    assert accepted, output
    assert _stored(repo) == MESSAGE


@pytest.mark.parametrize(
    "below",
    [
        "late text\n",
        "# note\nlate text\n",
        "late text\ndiff --git a/note.txt b/note.txt\n",
    ],
)
def test_text_below_an_own_scissors_line_is_checked(repo: Path, below: str) -> None:
    """Without ``--verbose`` Git stores that text, so it ends the message."""
    text = f"{MESSAGE}{SCISSORS}\n{below}"
    accepted, output = _commit(repo, text, "--quiet")
    assert not accepted
    assert "in order" in output


@pytest.mark.parametrize("option", ["--quiet", "--verbose"])
def test_trailers_below_an_own_scissors_line(repo: Path, option: str) -> None:
    """Git stores them without ``--verbose`` and drops them with it."""
    text = f"{SUBJECT}\n\nBody.\n{SCISSORS}\nMore.\n\n{TRAILERS}"
    accepted, output = _commit(repo, text, option)
    assert accepted is (option == "--quiet"), output


@pytest.mark.parametrize(
    "line", [f"Git cuts at {SCISSORS}", f">{SCISSORS[1:]} is where Git cuts"]
)
def test_a_scissors_mark_inside_a_line_is_text(repo: Path, line: str) -> None:
    """Git looks for the whole line, so a line that only mentions it stays."""
    text = f"{SUBJECT}\n\n{line}\n\n{TRAILERS}"
    accepted, output = _commit(repo, text, "--verbose")
    assert accepted, output
    assert _stored(repo) == text


def test_a_trailer_block_alone_is_refused(repo: Path) -> None:
    """Without the subject line Git would make the ``Seat:`` line the subject."""
    accepted, output = _commit(repo, f"\n{TRAILERS}", "--quiet")
    assert not accepted
    assert "needs a subject above it" in output


def test_a_comment_line_git_would_keep_is_refused(repo: Path) -> None:
    """Without an editor Git stores a ``#`` line, so it ends the message."""
    path = repo.parent / "message"
    path.write_bytes(f"{SUBJECT}\n\n{TRAILERS}# note\n".encode())
    result = _git(repo, "commit", "-F", str(path))
    assert result.returncode == 1
    assert "in order" in result.stderr


@pytest.mark.parametrize(
    ("arguments", "diagnostic"),
    [
        (["check_commit_authorship.py"], "git could not clean the commit message: "),
        (["check_commit_trailers.py"], "git could not clean the commit message: "),
        (["check_commit_subject.py", "--pattern=^feat", "--json"], "not_cleaned"),
    ],
)
def test_a_git_failure_refuses_the_message(
    tmp_path: Path, arguments: list[str], diagnostic: str
) -> None:
    """A Git that cannot read its settings gives a named diagnostic."""
    settings = tmp_path / "gitconfig"
    settings.write_text("[core\n")
    message = tmp_path / "COMMIT_EDITMSG"
    message.write_bytes(MESSAGE.encode())
    script = str(ROOT / "tools" / arguments[0])
    result = subprocess.run(
        [sys.executable, script, *arguments[1:], "--commit-hook", str(message)],
        env={**os.environ, "GIT_CONFIG_GLOBAL": str(settings), "GIT_EDITOR": "vi"},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode != 0
    assert diagnostic in result.stdout + result.stderr
    assert "Traceback" not in result.stderr
